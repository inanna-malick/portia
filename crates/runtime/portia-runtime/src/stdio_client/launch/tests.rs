use super::assets::resolve_worker_argv_with_options;
use super::*;
use crate::stdio_client::hash_local_file_sha256;
use crate::stdio_client::mount_state::resolve_cartridge_request_spec_with_env;
use std::io::{BufRead, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use crate::stdio_client::TEST_ENV_LOCK as ENV_LOCK;

struct EnvVarGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, val: Option<&str>) -> Self {
        let prev = std::env::var(key).ok();
        match val {
            Some(v) => std::env::set_var(key, v),
            None => std::env::remove_var(key),
        }
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

fn write_sample_inkling_cartridge(path: &Path) -> String {
    let w_down_orient: Vec<Vec<f64>> = (0..64)
        .map(|r| {
            if r % 2 == 0 {
                vec![0.15, 0.15]
            } else {
                vec![0.0, 0.0]
            }
        })
        .collect();
    let cart_json = serde_json::json!({
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 32,
        "widened_slots": 2,
        "banks": {
            "OrientTrunk": {
                "12@1": [{
                    "slot_lo": 32,
                    "slot_hi": 34,
                    "w_gate": [vec![0.2f64; 64], vec![-0.2f64; 64]],
                    "w_up": [vec![0.3f64; 64], vec![0.3f64; 64]],
                    "w_down": w_down_orient,
                    "pass_scale": [1.0, 1.0, 0.0]
                }]
            }
        }
    });
    std::fs::write(path, serde_json::to_vec_pretty(&cart_json).unwrap()).unwrap();
    hash_local_file_sha256(path).unwrap().0
}

#[test]
fn parsed_stock_and_explicit_file_named_stock_remain_distinct() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("stock");
    std::fs::write(&path, "{}").unwrap();
    let lookup = |spec| {
        resolve_worker_cartridge_path_from_spec(
            &[root.path().to_owned()], "2b-base", &spec, &WorkerLaunchOptions::default(),
        ).unwrap()
    };
    assert_eq!(lookup(CartridgeRequestSpec::from_optional_cli_path(Some(Path::new("stock")))), None);
    assert_eq!(lookup(CartridgeRequestSpec::ExplicitFile(PathBuf::from("stock"))), Some(path));
}

#[test]
fn auto_lookup_skips_frozen_base_archives_but_explicit_paths_remain_available() {
    let root = tempfile::tempdir().unwrap();
    let artifacts = root.path().join("artifacts");
    std::fs::create_dir(&artifacts).unwrap();
    for (alias, filename) in [
        ("0.8b-base", "portia_v3_unified_cartridge_08b_base.json"),
        ("2b-base", "portia_v3_unified_cartridge_2b_base.json"),
        ("4b-base", "portia_v3_unified_cartridge_4b_base.json"),
    ] {
        let path = artifacts.join(filename);
        std::fs::write(&path, "{}").unwrap();
        let lookup = |request| resolve_worker_cartridge_path_from_spec(
            &[root.path().to_owned()], alias, &request, &WorkerLaunchOptions::default(),
        ).unwrap();
        assert_eq!(lookup(CartridgeRequestSpec::AutoDefaultForModel), None);
        assert_eq!(lookup(CartridgeRequestSpec::ExplicitFile(path.clone())), Some(path));
    }
}

#[test]
fn auto_lookup_uses_installed_cartridge_names_for_unbundled_models() {
    let root = tempfile::tempdir().unwrap();
    let artifacts = root.path().join("artifacts");
    std::fs::create_dir(&artifacts).unwrap();
    let roots = [root.path().to_owned()];
    for (alias, filename) in [
        ("9b-base", "portia_v3_unified_cartridge_9b_base.json"),
        ("4b", "portia_v3_unified_cartridge_4b.json"),
    ] {
        let lookup = || {
            resolve_worker_cartridge_path_from_spec(
                &roots,
                alias,
                &CartridgeRequestSpec::AutoDefaultForModel,
                &WorkerLaunchOptions::default(),
            )
        };
        let missing = lookup().unwrap_err().to_string();
        assert!(missing.contains(filename), "{missing}");
        let installed = artifacts.join(filename);
        std::fs::write(&installed, "{}").unwrap();
        assert_eq!(lookup().unwrap(), Some(installed));
    }
}

struct MockHttpWorkerHandle {
    url: String,
    reloads: Arc<Mutex<Vec<Option<String>>>>,
    addr: std::net::SocketAddr,
    join_handle: std::thread::JoinHandle<()>,
}

fn spawn_mock_http_worker(initial_mounted: bool) -> MockHttpWorkerHandle {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let reloads: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let reloads_srv = Arc::clone(&reloads);
    let blobs: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::new()));
    let cur_sha: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cur_mounted = Arc::new(Mutex::new(initial_mounted));

    let handle = std::thread::spawn(move || {
        for stream_res in listener.incoming() {
            let Ok(mut stream) = stream_res else {
                break;
            };
            let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            let method = parts[0].to_string();
            let path = parts[1].to_string();
            let mut content_len = 0usize;
            loop {
                let mut hdr = String::new();
                if reader.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" || hdr == "\n" {
                    break;
                }
                if let Some((k, v)) = hdr.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body).is_err() {
                continue;
            }
            if path == "/shutdown" {
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                );
                break;
            }
            if let Some(sha) = path.strip_prefix("/blobs/") {
                match method.as_str() {
                    "HEAD" => {
                        let has = blobs.lock().unwrap().contains_key(sha);
                        let resp = if has {
                            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        } else {
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        };
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    "PUT" => {
                        blobs.lock().unwrap().insert(sha.to_string(), body);
                        let resp = "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"stored\":true}";
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    _ => {}
                }
                continue;
            }

            let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let op = val.get("op").and_then(|v| v.as_str()).unwrap_or("");
            let out_json = match op {
                "runtime_metadata" => {
                    let sha_now = cur_sha.lock().unwrap().clone();
                    let mounted_now = *cur_mounted.lock().unwrap();
                    serde_json::json!({
                        "status": "runtime_metadata",
                        "provenance": {
                            "requested_model": "thinkingmachines/Inkling-2-Mini",
                            "cartridge_mounted": mounted_now,
                            "cartridge_sha256": sha_now,
                        },
                        "available_banks": if sha_now.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                    })
                }
                "reload_cartridge_bundle" => {
                    let req_blob = val
                        .get("cartridge_blob_sha256")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned);
                    reloads_srv.lock().unwrap().push(req_blob.clone());
                    *cur_mounted.lock().unwrap() = req_blob.is_some();
                    *cur_sha.lock().unwrap() = req_blob.clone();
                    serde_json::json!({
                        "status": "runtime_metadata",
                        "provenance": {
                            "requested_model": "thinkingmachines/Inkling-2-Mini",
                            "cartridge_mounted": req_blob.is_some(),
                            "cartridge_sha256": req_blob,
                        },
                        "available_banks": if req_blob.is_some() { vec!["OrientTrunk"] } else { Vec::<&str>::new() }
                    })
                }
                _ => serde_json::json!({"status": "error", "message": "unexpected op"}),
            };
            let out_str = out_json.to_string();
            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                out_str.len(),
                out_str
            );
            let _ = stream.write_all(http_resp.as_bytes());
        }
    });

    MockHttpWorkerHandle {
        url: format!("http://{addr}/rpc"),
        reloads,
        addr,
        join_handle: handle,
    }
}

#[test]
fn unpatched_base_always_sends_reload_cartridge_bundle_none_and_env_parity_across_stdio_and_http() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let cart_path = tmp.path().join("parity_cart.json");
    let expected_sha = write_sample_inkling_cartridge(&cart_path);

    // Pure unit check on `resolve_cartridge_request_spec_with_env`:
    assert_eq!(
        resolve_cartridge_request_spec_with_env(
            &CartridgeRequestSpec::AutoDefaultForModel,
            Some("none")
        ),
        CartridgeRequestSpec::UnpatchedBase
    );
    assert_eq!(
        resolve_cartridge_request_spec_with_env(
            &CartridgeRequestSpec::AutoDefaultForModel,
            Some("stock")
        ),
        CartridgeRequestSpec::UnpatchedBase
    );
    assert_eq!(
        resolve_cartridge_request_spec_with_env(
            &CartridgeRequestSpec::AutoDefaultForModel,
            Some(cart_path.to_str().unwrap())
        ),
        CartridgeRequestSpec::ExplicitFile(cart_path.clone())
    );

    // Verify `resolve_worker_argv_with_options` / `spawn_default_with_options` normalizes
    // `options.model_family` alias (`"2b-base"` -> `"Qwen/Qwen3.5-2B-Base"`):
    let alias_opts = WorkerLaunchOptions {
        model_family: Some("2b-base".to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    {
        let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", Some("none"));
        let (_py, argv) =
            resolve_worker_argv_with_options("Qwen/Qwen3.5-2B-Base", &CartridgeRequestSpec::AutoDefaultForModel, &alias_opts).unwrap();
        let fam_idx = argv.iter().position(|a| a == "--model-family").unwrap();
        assert_eq!(argv[fam_idx + 1], "Qwen/Qwen3.5-2B-Base");
        let cart_idx = argv.iter().position(|a| a == "--cartridge-json").unwrap();
        assert_eq!(argv[cart_idx + 1], "none");
    }

    // Start mock HTTP worker with `initial_mounted = false`:
    // - Connecting with `UnpatchedBase` when `cartridge_mounted == false` MUST NOT send a
    //   redundant `ReloadCartridgeBundle(None)` (which would clear or trip `DaemonBusyError`
    //   on warm episode KV slots during `flight resume/fork/deflate/xray` and `--jobs N`).
    // - Connecting after a cartridge is mounted (`cartridge_mounted == true`) MUST send
    //   `ReloadCartridgeBundle(None)` to unmount it cleanly.
    let MockHttpWorkerHandle {
        url,
        reloads,
        addr,
        join_handle: handle,
    } = spawn_mock_http_worker(false);
    let inkling_opts = WorkerLaunchOptions {
        model_family: Some("inkling".to_string()),
        allow_cartridge_model_mismatch: false,
        trace_jsonl: None,
    };
    let shell_cmd_unmounted = "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get(\"op\") == \"runtime_metadata\":\n        print(json.dumps({\"status\":\"runtime_metadata\",\"provenance\":{\"requested_model\":\"thinkingmachines/Inkling-2-Mini\",\"cartridge_mounted\":False},\"available_banks\":[]}), flush=True)\n    else:\n        print(json.dumps({\"status\":\"ok\"}), flush=True)\n'";
    let shell_cmd_mounted = format!(
        "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    if req.get(\"op\") == \"runtime_metadata\":\n        print(json.dumps({{\"status\":\"runtime_metadata\",\"provenance\":{{\"requested_model\":\"thinkingmachines/Inkling-2-Mini\",\"cartridge_mounted\":True,\"cartridge_sha256\":{expected_sha:?}}},\"available_banks\":[\"OrientTrunk\"]}}), flush=True)\n    else:\n        print(json.dumps({{\"status\":\"ok\"}}), flush=True)\n'"
    );

    // 1. Explicit `UnpatchedBase` (`--cartridge none`) on an already-unmounted HTTP worker
    //    preserves warm KV slots with zero redundant `ReloadCartridgeBundle(None)` RPCs:
    {
        let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", None);
        let http_none = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::UnpatchedBase,
            &url,
            "none",
            false,
            &inkling_opts,
        )
        .unwrap();
        assert!(http_none.mounted_cartridge().is_unpatched_base_trunk());
        assert!(reloads.lock().unwrap().is_empty());

        // Qwen `CustomShellStdio` must also handshake `RuntimeMetadata` fail-closed on
        // `AutoDefaultForModel` and reject silent `unknown_op` / digest mismatches:
        let qwen_unknown_op_cmd = "python3 -u -c 'import json, sys\nfor line in sys.stdin:\n    req = json.loads(line)\n    print(json.dumps({\"status\":\"unknown_op\",\"op\":str(req.get(\"op\"))}), flush=True)\n'";
        let qwen_err = spawn_configured_worker(
            "Qwen/Qwen3.5-0.8B-Base",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            Some(qwen_unknown_op_cmd),
            "default",
            false,
            &WorkerLaunchOptions::default(),
        );
        assert!(
            qwen_err.is_err(),
            "Qwen CustomShellStdio must fail closed when runtime_metadata handshake is unsupported"
        );
    }

    // 2. `PORTIA_CARTRIDGE_JSON=/path/to/cart.json` under `AutoDefaultForModel` (`cartridge: None`)
    //    resolves identically across Default Stdio argv, CustomShellStdio, and ResidentHttp, and
    //    rejects remote shell workers whose `RuntimeMetadata` lacks the expected cartridge digest:
    {
        let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", cart_path.to_str());
        let (_py, stdio_argv) = resolve_worker_argv_with_options(
            "thinkingmachines/Inkling-2-Mini",
            &CartridgeRequestSpec::AutoDefaultForModel,
            &inkling_opts,
        )
        .unwrap();
        let c_idx = stdio_argv
            .iter()
            .position(|a| a == "--cartridge-json")
            .unwrap();
        assert_eq!(Path::new(&stdio_argv[c_idx + 1]), cart_path.as_path());

        let mismatch_err = spawn_configured_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            Some(shell_cmd_unmounted),
            "env-cart",
            false,
            &inkling_opts,
        );
        assert!(
            mismatch_err.is_err(),
            "CustomShellStdio must reject unmounted remote worker when cartridge is expected"
        );

        let shell_worker = spawn_configured_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            Some(&shell_cmd_mounted),
            "env-cart",
            false,
            &inkling_opts,
        )
        .unwrap();
        let http_worker = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            &url,
            "env-cart",
            false,
            &inkling_opts,
        )
        .unwrap();
        assert_eq!(
            shell_worker.mounted_cartridge(),
            http_worker.mounted_cartridge()
        );
        assert!(shell_worker.has_manifest_bank(CartridgeBank::OrientTrunk));
        assert_eq!(
            reloads.lock().unwrap().as_slice(),
            &[Some(expected_sha.clone())]
        );
    }

    // 3. `PORTIA_CARTRIDGE_JSON=none` unmounts the mounted cartridge (`ReloadCartridgeBundle(None)`),
    //    and a subsequent `PORTIA_CARTRIDGE_JSON=stock` on the now-unmounted worker skips redundant reload:
    for sentinel in ["none", "stock"] {
        let _env = EnvVarGuard::set("PORTIA_CARTRIDGE_JSON", Some(sentinel));
        let (_py, stdio_argv) = resolve_worker_argv_with_options(
            "thinkingmachines/Inkling-2-Mini",
            &CartridgeRequestSpec::AutoDefaultForModel,
            &inkling_opts,
        )
        .unwrap();
        let c_idx = stdio_argv
            .iter()
            .position(|a| a == "--cartridge-json")
            .unwrap();
        assert_eq!(stdio_argv[c_idx + 1], "none");

        let unexpected_mount_err = spawn_configured_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            Some(&shell_cmd_mounted),
            sentinel,
            false,
            &inkling_opts,
        );
        assert!(
            unexpected_mount_err.is_err(),
            "CustomShellStdio must reject mounted remote worker when {sentinel} was requested"
        );

        let shell_worker = spawn_configured_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            Some(shell_cmd_unmounted),
            sentinel,
            false,
            &inkling_opts,
        )
        .unwrap();
        let http_worker = connect_configured_http_worker(
            "thinkingmachines/Inkling-2-Mini",
            &portia_core::CartridgeRequestSpec::AutoDefaultForModel,
            &url,
            sentinel,
            false,
            &inkling_opts,
        )
        .unwrap();
        assert!(shell_worker.mounted_cartridge().is_unpatched_base_trunk());
        assert_eq!(
            shell_worker.mounted_cartridge(),
            http_worker.mounted_cartridge()
        );
    }
    assert_eq!(
        reloads.lock().unwrap().as_slice(),
        &[Some(expected_sha), None]
    );

    if let Ok(mut stop_sock) = std::net::TcpStream::connect(addr) {
        let _ = stop_sock
            .write_all(b"POST /shutdown HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    }
    let _ = handle.join();
}
