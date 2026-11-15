use super::*;
use crate::client::rpc_call_unix_socket;
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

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

#[test]
fn unix_socket_server_handles_requests_protects_regular_files_and_validates_sun_len() {
    let long_path = PathBuf::from(format!("/tmp/{}.sock", "x".repeat(110)));
    let len_err = serve_unix_socket(
        &long_path,
        RpcServerCliArgs {
            default_model: "0.8b-base".to_string(),
            default_cartridge: None,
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
                default_cartridge: None,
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
                default_cartridge: None,
                worker_cmd: None,
                model_family: None,
                allow_cartridge_model_mismatch: false,
            },
        )
        .unwrap();
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        if let Ok(pong) = rpc_call_unix_socket(&sock, "ping", json!({})) {
            assert_eq!(pong, json!({"pong": true}));
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for Unix socket listener"
        );
        std::thread::sleep(std::time::Duration::from_millis(15));
    }

    let listed = rpc_call_unix_socket(&sock, "session.list", json!({})).unwrap();
    assert_eq!(listed, json!({"count": 0, "sessions": []}));

    let shut = rpc_call_unix_socket(&sock, "daemon.shutdown", json!({})).unwrap();
    assert_eq!(shut["status"], json!("shutting_down"));
    handle.join().unwrap();
    assert!(!sock.exists(), "socket file must be unlinked on shutdown");
    let _ = std::fs::remove_file(socket_sidecar_lock_path(&sock, ".lock"));
}
