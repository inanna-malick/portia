use super::super::client::rpc_call_unix_socket;
use super::super::flock::{socket_sidecar_lock_path, MAX_UNIX_SOCKET_PATH_BYTES};
use super::*;
use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::json;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn worker_defaults_lower_to_flat_open_params_without_inventing_overrides() {
    let defaults = crate::DaemonSpawnConfig::default();
    let open = defaults.to_open_session_args(":memory:".into()).unwrap();
    assert_eq!(
        serde_json::to_value(open).unwrap(),
        json!({"db": ":memory:"})
    );
    assert_eq!(
        RpcServerCliArgs::try_from(defaults).unwrap().default_model,
        RpcServerCliArgs::DEFAULT_MODEL
    );

    let overrides = crate::DaemonSpawnConfig {
        default_model: Some(
            portia_core::ModelSourceSpec::parse_wire_strict("/client/checkpoint").unwrap(),
        ),
        default_cartridge: portia_core::CartridgeRequestSpec::UnpatchedBase,
        worker_cmd: Some("worker --stdio".into()),
        model_family: Some("2b-base".into()),
        allow_cartridge_model_mismatch: true,
    };
    let open = overrides.to_open_session_args(":memory:".into()).unwrap();
    let server = RpcServerCliArgs::try_from(overrides).unwrap();
    assert_eq!(
        serde_json::to_value(open).unwrap(),
        json!({
            "db": ":memory:", "model": server.default_model, "cartridge": "none",
            "worker_cmd": server.worker_cmd, "model_family": server.model_family,
            "allow_cartridge_model_mismatch": true
        })
    );
    assert!(server.allow_cartridge_model_mismatch);
    assert!(serde_json::from_value::<crate::OpenSessionArgs>(json!({
        "db": ":memory:", "isolate_copy": true
    }))
    .is_err());
}

#[test]
fn explicit_file_named_stock_stays_a_file_on_both_daemon_wires() {
    let config = crate::DaemonSpawnConfig {
        default_cartridge: portia_core::CartridgeRequestSpec::ExplicitFile("stock".into()),
        ..Default::default()
    };
    let expected = std::env::current_dir().unwrap().join("stock");
    let open = config.to_open_session_args(":memory:".into()).unwrap();
    assert_eq!(open.cartridge.as_deref(), expected.to_str());
    assert!(config.daemon_argv(Path::new("/tmp/socket")).unwrap().iter().any(|arg| {
        arg == std::ffi::OsStr::new(&format!("--default-cartridge={}", expected.display()))
    }));
    let server = RpcServerCliArgs::try_from(config).unwrap();
    assert_eq!(server.default_cartridge, portia_core::CartridgeRequestSpec::ExplicitFile(expected));
}

#[test]
fn resolved_model_paths_must_round_trip_before_daemon_contact() {
    use portia_core::{CanonicalClientPath, ModelSourceSpec};
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::net::UnixListener;

    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let socket = dir.path().join("daemon.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    listener.set_nonblocking(true).unwrap();
    let config_for = |name: &OsStr| crate::DaemonSpawnConfig {
        default_model: Some(ModelSourceSpec::LocalCheckpointDir {
            path: CanonicalClientPath::try_new(dir.path().join(name)).unwrap(),
            inferred_family: None,
        }),
        ..Default::default()
    };
    for (bad, reason) in [
        (OsStr::from_bytes(b"model-\xff"), "UTF-8"),
        (OsStr::new("model\u{2003}"), "round-trip"),
    ] {
        let config = config_for(bad);
        for error in [
            config.to_open_session_args(":memory:".into()).unwrap_err(),
            crate::ensure_daemon_listening_or_spawn(&socket, &config).unwrap_err(),
            RpcServerCliArgs::try_from(config).unwrap_err(),
        ] {
            assert!(error.to_string().contains(reason), "{error}");
        }
    }
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    let literal = OsStr::new("model \u{fffd}");
    let open = config_for(literal)
        .to_open_session_args(":memory:".into())
        .unwrap();
    assert_eq!(open.model.as_deref(), dir.path().join(literal).to_str());
}

#[test]
fn daemon_argv_binds_each_value_to_its_own_option() {
    let config = crate::DaemonSpawnConfig {
        default_model: Some(portia_core::ModelSourceSpec::parse_wire_strict("-org/model").unwrap()),
        default_cartridge: portia_core::CartridgeRequestSpec::ExplicitFile("/client/-cartridge".into()),
        worker_cmd: Some("--worker --stdio".into()),
        model_family: Some("-org/family".into()),
        allow_cartridge_model_mismatch: true,
    };
    assert_eq!(
        config.daemon_argv(Path::new("-socket")).unwrap(),
        [
            "rpc",
            "--unix-socket=-socket",
            "--resolved-default-model=-org/model",
            "--default-cartridge=/client/-cartridge",
            "--worker-cmd=--worker --stdio",
            "--model-family=-org/family",
            "--allow-cartridge-model-mismatch",
        ]
    );
}

fn short_tmp_socket_path(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = PathBuf::from(format!("/tmp/prt-{}-{}-{n}.sock", std::process::id(), tag));
    assert!(
        path.as_os_str().as_encoded_bytes().len() <= 60,
        "test socket path must be <= 60 bytes for macOS TMPDIR parity: {:?}",
        path
    );
    path
}

fn wait_for_socket_ready(sock: &Path) {
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    loop {
        if let Ok(pong) = rpc_call_unix_socket(sock, "ping", json!({})) {
            assert_eq!(pong, json!({"pong": true}));
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for Unix socket listener at {:?}",
            sock
        );
        std::thread::sleep(Duration::from_millis(15));
    }
}

#[test]
fn unix_socket_server_handles_requests_protects_regular_files_and_validates_sun_len() {
    let long_path = PathBuf::from(format!("/tmp/{}.sock", "x".repeat(110)));
    let len_err = serve_unix_socket(
        &long_path,
        RpcServerCliArgs {
            default_model: "0.8b-base".to_string(),
            default_cartridge: Default::default(),
            worker_cmd: None,
            model_family: None,
            allow_cartridge_model_mismatch: false,
        },
    )
    .expect_err("path > 103 bytes must fail Darwin SUN_LEN check");
    assert!(format!("{len_err:#}").contains("SUN_LEN"));

    let td = tempfile::tempdir().unwrap();
    let precious_db = td.path().join("my.sqlite");
    std::fs::write(&precious_db, b"SQLite format 3\0precious-data").unwrap();
    if precious_db.as_os_str().as_encoded_bytes().len() <= MAX_UNIX_SOCKET_PATH_BYTES {
        let reg_err = serve_unix_socket(
            &precious_db,
            RpcServerCliArgs {
                default_model: "0.8b-base".to_string(),
                default_cartridge: Default::default(),
                worker_cmd: None,
                model_family: None,
                allow_cartridge_model_mismatch: false,
            },
        )
        .expect_err("must refuse to unlink regular file");
        assert!(format!("{reg_err:#}").contains("refusing to unlink"));
        assert!(precious_db.is_file(), "regular file must never be deleted");
    }

    let sock = short_tmp_socket_path("srv");
    let _ = std::fs::remove_file(&sock);
    let sock_bg = sock.clone();
    let handle = std::thread::spawn(move || {
        serve_unix_socket(
            &sock_bg,
            RpcServerCliArgs {
                default_model: "0.8b-base".to_string(),
                default_cartridge: Default::default(),
                worker_cmd: None,
                model_family: None,
                allow_cartridge_model_mismatch: false,
            },
        )
        .unwrap();
    });

    wait_for_socket_ready(&sock);

    let listed = rpc_call_unix_socket(&sock, "session.list", json!({})).unwrap();
    assert_eq!(listed, json!({"count": 0, "sessions": []}));

    let shut = rpc_call_unix_socket(&sock, "daemon.shutdown", json!({})).unwrap();
    assert_eq!(shut["status"], json!("shutting_down"));
    handle.join().unwrap();
    assert!(!sock.exists(), "socket file must be unlinked on shutdown");
    let _ = std::fs::remove_file(socket_sidecar_lock_path(&sock, ".lock"));
}

#[test]
fn unix_socket_tokio_loop_serves_sqlx_sessions_and_wakes_idle_clients_on_shutdown() {
    let td = tempfile::tempdir().unwrap();
    let db_path = td.path().join("sock_db.sqlite");
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(db_path.clone()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);
             INSERT INTO items VALUES (1, 'anchor'), (2, 'keel');",
        )
        .unwrap();
    let worker_py = td.path().join("noop_worker.py");
    std::fs::write(
        &worker_py,
        "import json, sys\nfor l in sys.stdin:\n  if not l.strip(): continue\n  req = json.loads(l)\n  if req.get('op') == 'runtime_metadata': print(json.dumps({'status':'runtime_metadata','provenance':{'cartridge_mounted':False,'cartridge_sha256':None}}), flush=True)\n  else: print(json.dumps({'status':'prefilled','token_ids':[]}), flush=True)\n",
    )
    .unwrap();

    let sock = short_tmp_socket_path("sqlx");
    let _ = std::fs::remove_file(&sock);
    let sock_bg = sock.clone();
    let worker_cmd = format!("python3 -u {}", worker_py.display());
    let handle = std::thread::spawn(move || {
        serve_unix_socket(
            &sock_bg,
            RpcServerCliArgs {
                default_model: "0.8b-base".to_string(),
                default_cartridge: Default::default(),
                worker_cmd: Some(worker_cmd),
                model_family: None,
                allow_cartridge_model_mismatch: false,
            },
        )
        .unwrap();
    });

    wait_for_socket_ready(&sock);

    // Keep an open persistent idle client socket connected while another client drives SQLite + shutdown.
    let mut idle_peer = StdUnixStream::connect(&sock).unwrap();
    idle_peer
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n")
        .unwrap();
    idle_peer.flush().unwrap();

    let opened = rpc_call_unix_socket(
        &sock,
        "session.open",
        json!({ "db": db_path.display().to_string(), "cartridge": "none" }),
    )
    .unwrap();
    assert_eq!(opened["session_id"], json!("s-1"));

    let queried = rpc_call_unix_socket(
        &sock,
        "session.query",
        json!({ "session_id": "s-1", "sql": "SELECT name FROM items ORDER BY id" }),
    )
    .unwrap();
    assert_eq!(queried["rows"], json!([["anchor"], ["keel"]]));

    let shut = rpc_call_unix_socket(&sock, "daemon.shutdown", json!({})).unwrap();
    assert_eq!(shut["status"], json!("shutting_down"));
    assert_eq!(shut["closed_sessions"], json!(1));

    // Daemon must terminate promptly even while `idle_peer` has not explicitly closed yet.
    handle.join().unwrap();
    drop(idle_peer);
    assert!(!sock.exists(), "socket file must be unlinked on shutdown");
    let _ = std::fs::remove_file(socket_sidecar_lock_path(&sock, ".lock"));
}

#[test]
fn serve_unix_socket_runs_cleanly_inside_single_threaded_tokio_runtime() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current_thread tokio runtime");

    rt.block_on(async {
        let sock = short_tmp_socket_path("st1");
        let _ = std::fs::remove_file(&sock);
        let sock_client = sock.clone();

        let client_thread = std::thread::spawn(move || {
            wait_for_socket_ready(&sock_client);
            let listed = rpc_call_unix_socket(&sock_client, "session.list", json!({})).unwrap();
            assert_eq!(listed, json!({"count": 0, "sessions": []}));
            let shut = rpc_call_unix_socket(&sock_client, "daemon.shutdown", json!({})).unwrap();
            assert_eq!(shut["status"], json!("shutting_down"));
        });

        serve_unix_socket(
            &sock,
            RpcServerCliArgs {
                default_model: "0.8b-base".to_string(),
                default_cartridge: Default::default(),
                worker_cmd: None,
                model_family: None,
                allow_cartridge_model_mismatch: false,
            },
        )
        .expect("serve_unix_socket inside current_thread runtime must not panic");

        client_thread.join().unwrap();
        assert!(!sock.exists(), "socket file must be unlinked on shutdown");
        let _ = std::fs::remove_file(socket_sidecar_lock_path(&sock, ".lock"));
    });
}

#[test]
fn rpc_client_verifies_so_peercred_uid_before_sending_request_bytes() {
    use super::super::client::{
        current_effective_uid, rpc_call_unix_socket_with_expected_uid,
    };
    use std::io::Read;

    let sock = short_tmp_socket_path("uid");
    let _ = std::fs::remove_file(&sock);
    let listener = StdUnixListener::bind(&sock).expect("bind test UnixListener");

    let reader_thread = std::thread::spawn(move || {
        let (mut accepted, _) = listener.accept().expect("accept client connection");
        let _ = accepted.set_read_timeout(Some(Duration::from_secs(2)));
        let mut received = Vec::new();
        let _ = accepted.read_to_end(&mut received);
        received
    });

    let wrong_uid = current_effective_uid().wrapping_add(1);
    let err = rpc_call_unix_socket_with_expected_uid(
        &sock,
        "session.open",
        json!({ "db": "postgres://secret_user:secret_pass@127.0.0.1:5432/prod" }),
        Some(Duration::from_secs(2)),
        wrong_uid,
    )
    .expect_err("UID mismatch must reject untrusted Unix socket listener");

    let msg = format!("{err:#}");
    assert!(
        msg.contains("untrusted listener") && msg.contains("effective UID"),
        "unexpected error message: {msg}"
    );
    let leaked_bytes = reader_thread.join().expect("join listener reader");
    assert!(
        leaked_bytes.is_empty(),
        "client must send 0 bytes when SO_PEERCRED UID mismatches, but leaked {} bytes",
        leaked_bytes.len()
    );
    let _ = std::fs::remove_file(&sock);
}
