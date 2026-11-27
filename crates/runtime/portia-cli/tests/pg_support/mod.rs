//! Shared ephemeral PostgreSQL 17 test cluster (`initdb` + `pg_ctl`) for `portia-cli` integration suites.

use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;

fn find_in_path(bin_name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(bin_name))
        .find(|candidate| candidate.is_file())
}

pub struct PostgresTestCluster {
    pg_ctl: PathBuf,
    data_dir: PathBuf,
    port: u16,
    _temp_dir: tempfile::TempDir,
}

impl PostgresTestCluster {
    pub fn try_start() -> Option<Self> {
        let (initdb, pg_ctl) = (find_in_path("initdb")?, find_in_path("pg_ctl")?);
        let temp_dir = tempfile::Builder::new()
            .prefix("portia_pg17_")
            .tempdir()
            .unwrap();
        let data_dir = temp_dir.path().join("pgdata");
        let sock_dir = temp_dir.path().join("pgsock");
        let log_file = temp_dir.path().join("postgres.log");
        std::fs::create_dir_all(&sock_dir).unwrap();

        let init_out = Command::new(&initdb)
            .arg("-D")
            .arg(&data_dir)
            .args(["-U", "postgres", "--auth=trust", "--no-sync", "-E", "UTF8"])
            .env("LC_ALL", "C")
            .output()
            .expect("failed to invoke initdb");
        assert!(
            init_out.status.success(),
            "initdb failed: {}",
            String::from_utf8_lossy(&init_out.stderr)
        );

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let pg_opts = format!("-k {} -h 127.0.0.1 -p {port} -F", sock_dir.display());
        let start_out = Command::new(&pg_ctl)
            .arg("-D")
            .arg(&data_dir)
            .arg("-l")
            .arg(&log_file)
            .args(["-w", "-o", &pg_opts, "start"])
            .output()
            .expect("failed to invoke pg_ctl start");
        assert!(
            start_out.status.success(),
            "pg_ctl start failed: {}\n{}",
            String::from_utf8_lossy(&start_out.stderr),
            std::fs::read_to_string(&log_file).unwrap_or_default()
        );
        Some(Self {
            pg_ctl,
            data_dir,
            port,
            _temp_dir: temp_dir,
        })
    }

    pub fn url_with_secret(&self, secret: &str) -> String {
        format!("postgres://postgres:{secret}@127.0.0.1:{}/postgres", self.port)
    }

    #[allow(dead_code)]
    pub fn redacted_url(&self) -> String {
        format!("postgres://postgres:***@127.0.0.1:{}/postgres", self.port)
    }
}

impl Drop for PostgresTestCluster {
    fn drop(&mut self) {
        let _ = Command::new(&self.pg_ctl)
            .arg("-D")
            .arg(&self.data_dir)
            .args(["-m", "immediate", "-w", "stop"])
            .output();
    }
}
