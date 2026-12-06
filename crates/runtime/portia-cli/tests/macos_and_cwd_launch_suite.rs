//! Live OS-process integration suite proving `portia-cli` (`run` and `rpc --stdio`) launches cleanly
//! from an unrelated out-of-repo working directory (`pwd != portia_repo_root`), provisions
//! `.venv/bin/python` via `uv sync` **before** resolving `python_bin` on a fresh clone, and
//! routes all `uv sync` stdout traffic strictly to `stderr` so JSON-RPC 2.0 `stdio` streams
//! never corrupt.

use portia_sql::{DbTarget, SqlxMultiDbBackend};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const STUB_STDIO_WORKER_PY: &str = r#"import hashlib, json, os, pathlib, sys

args = sys.argv[1:]
cart_path, model_path = None, "Qwen/Qwen3.5-0.8B-Base"
for i, a in enumerate(args):
    if a == "--cartridge-json" and i + 1 < len(args):
        cart_path = args[i + 1]
    elif a == "--model-path" and i + 1 < len(args):
        model_path = args[i + 1]

cart_sha = cart_fam = resolved_cart = None
mounted = False
if cart_path and cart_path.lower() != "none":
    p = pathlib.Path(cart_path)
    raw_bytes = p.read_bytes()
    cart_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_json = json.loads(raw_bytes)
    cart_fam = (raw_json.get("header") or {}).get("model_family") or raw_json.get("model_id")
    resolved_cart, mounted = str(p.resolve()), True

SCRIPT_TURNS = [
    [(74636, " Probe", [74636]), (60, "]", [60]), (1001, " Inspect schema.\n", [1001, 198]),
     (2001, "DESCRIBE items;", [2001]), (198, "\n</sql>", [198, 523])],
    [(4310, " Read", [4310]), (60, "]", [60]), (1002, " Read items.\n", [1002, 198]),
     (2002, "SELECT id, name FROM items ORDER BY id", [2002]), (198, "\n</sql>", [198, 523])],
    [(5536, " Result", [5536]), (60, "]", [60]), (1003, " Return summary.\n", [1003, 198]),
     (2003, '{"rows": [{"count": 1, "first": "hydrofoil"}], "summary": "Verified."}', [2003]), (198, "\n</result>", [198, 523])],
]
turn_idx = tok_idx = 0

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {"status": "runtime_metadata", "provenance": {
            "requested_model": model_path, "resolved_model_family": cart_fam or "Qwen/Qwen3.5-0.8B-Base",
            "cartridge_model_family": cart_fam, "cartridge_sha256": cart_sha, "cartridge_path": resolved_cart,
            "model_mismatch_override": False, "cartridge_mounted": mounted, "actual_model_loaded": True,
            "checkpoint_revision": "stub-rev", "resolved_model_path": model_path,
            "device": "mps", "dtype": "torch.bfloat16",
        }}
    elif op in ("reset_session", "begin_task"):
        turn_idx = tok_idx = 0
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else []}
    elif op == "prefill":
        resp = {"status": "prefilled", "token_ids": [tid for batch in req.get("token_batches", []) for tid in batch] if req.get("token_batches") else [11, 12]}
    elif op == "generate_raw_tokens":
        resp = {"status": "unknown_op", "op": "generate_raw_tokens"}
    elif op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req["src_kv_slot"], "dst_kv_slot": req["dst_kv_slot"], "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req["kv_slot"], "existed": True}
    elif op == "sample_token" and req.get("phase") == "ThinkingBody":
        resp = {"status": "sampled_token", "token_id": 248069, "token_piece": "</think>"}
    elif op == "sample_token":
        tid, piece, tids = SCRIPT_TURNS[turn_idx][tok_idx]
        tok_idx += 1
        if tok_idx >= len(SCRIPT_TURNS[turn_idx]):
            turn_idx, tok_idx = turn_idx + 1, 0
        resp = {"status": "sampled_token", "token_id": tid, "token_piece": piece, "token_ids": tids}
    elif op == "consume_token":
        resp = {"status": "consumed_token", "token_ids": [int(req["token_id"])]}
    else:
        resp = {"status": "error", "message": f"unexpected op: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;

fn write_executable(path: &Path, contents: &str) {
    std::fs::write(path, contents).unwrap();
    let mut perms = std::fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms).unwrap();
}

fn write_snapshot(snapshot: &Path, family: &str, width: usize, layers: usize, intermediate: usize) {
    std::fs::create_dir_all(snapshot).unwrap();
    std::fs::write(
        snapshot.join("config.json"),
        json!({"_name_or_path": family, "model_type": "qwen3_5","dtype":"bfloat16", "hidden_size": width,
            "num_attention_heads": 8, "num_key_value_heads": 2, "num_hidden_layers": layers, "layer_types": (0..layers).map(|i|if i%4==3 { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(), "intermediate_size": intermediate})
        .to_string(),
    )
    .unwrap();
    // A valid empty safetensors file binds this offline fixture's weight metadata.
    std::fs::write(snapshot.join("model.safetensors"), [8, 0, 0, 0, 0, 0, 0, 0, b'{', b'}', 32, 32, 32, 32, 32, 32]).unwrap();
    std::fs::write(snapshot.join("tokenizer.json"),include_bytes!("../../../cartridges/portia-sql-recipes/tests/fixtures/sql_recipe_tokenizer.json")).unwrap();
}

fn compile_plan(cwd: &Path, model: &str, out: &str) -> Command {
    let mut compile = Command::new(env!("CARGO_BIN_EXE_portia-cli"));
    compile.current_dir(cwd).env("HF_HUB_CACHE", cwd.join("hub")).args([
        "compile",
        "--model",
        model,
        "--emit-circuit-plan",
        "--out-json",
        out,
    ]);
    compile
}

#[cfg(target_os = "linux")]
#[test]
fn compile_rejects_fifo_config_without_waiting_for_a_writer() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path();
    std::fs::write(
        cwd.join("portia_model_provenance.json"),
        r#"{"model_family":"Qwen/Qwen3.5-4B-Base"}"#,
    )
    .unwrap();
    assert!(Command::new("mkfifo")
        .arg(cwd.join("config.json"))
        .status()
        .unwrap()
        .success());
    let cli = compile_plan(cwd, ".", "plan.json");
    let output = Command::new("timeout")
        .current_dir(cwd)
        .arg("5")
        .arg(cli.get_program())
        .args(cli.get_args())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("regular config.json"),
        "{output:?}"
    );
    assert!(!cwd.join("plan.json").exists());
}

#[test]
fn compile_prefers_relative_snapshot_over_catalog_alias() {
    let dir = tempfile::tempdir().unwrap();
    let snapshot = dir.path().join("4b-base");
    write_snapshot(&snapshot, "Qwen/Qwen3.5-2B-Base", 2048, 24, 6144);
    let mut compile = compile_plan(dir.path(), "4b-base", "plan.json");
    let output = compile.output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains(
            snapshot
                .canonicalize()
                .unwrap()
                .join("tokenizer.json")
                .to_str()
                .unwrap()
        ),
        "{stderr}"
    );
    let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(receipt["d_model"], 2048);

    std::fs::write(
        snapshot.join("portia_model_provenance.json"),
        r#"{"model_family":"Qwen/Qwen3.5-4B-Base"}"#,
    )
    .unwrap();
    let output = compile.output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(
        stderr.contains("conflicting snapshot identities")
            && stderr.contains("Qwen/Qwen3.5-4B-Base")
            && stderr.contains("Qwen/Qwen3.5-2B-Base")
            && stderr.contains("config.json"),
        "{stderr}"
    );
    assert!(!stderr.contains("--model-family"), "{stderr}");
}

#[test]
fn compile_resolves_symlinks_before_parent_components_and_rejects_outer_whitespace() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path();
    write_snapshot(&cwd.join("snap"), "Qwen/Qwen3.5-4B-Base", 2560, 32, 9216);
    let two_b = "Qwen/Qwen3.5-2B-Base";
    write_snapshot(&cwd.join("snap "), two_b, 2048, 24, 6144);
    write_snapshot(&cwd.join("nested/snap"), two_b, 2048, 24, 6144);
    std::fs::create_dir(cwd.join("nested/child")).unwrap();
    std::os::unix::fs::symlink("nested/child", cwd.join("link")).unwrap();
    let output = compile_plan(cwd, "./link/../snap", "plan")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let plan = std::fs::read(cwd.join("plan")).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&plan).unwrap()["domain_spec"]["d_model"],
        2048
    );
    std::os::unix::fs::symlink("snap ", cwd.join("link-to-space")).unwrap();
    for path in ["./snap ", "./link-to-space"] {
        let output = compile_plan(cwd, path, "plan").output().unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("whitespace"));
        assert_eq!(std::fs::read(cwd.join("plan")).unwrap(), plan);
    }
}

#[test]
fn regular_file_does_not_shadow_catalog_alias_but_is_not_a_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let snapshot = dir.path().join("hub/models--Qwen--Qwen3.5-4B-Base/snapshots/local");
    write_snapshot(&snapshot, "Qwen/Qwen3.5-4B-Base", 2560, 32, 9216);
    let mut compile = compile_plan(dir.path(), "4b-base", "4b-base");
    for _ in 0..2 {
        let output = compile.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&output.stdout).unwrap()["d_model"],
            2560
        );
    }
    let output = compile_plan(dir.path(), "./4b-base", "not-written")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not a snapshot directory"));
    assert!(!dir.path().join("not-written").exists());
    std::fs::write(dir.path().join("Qwen"), b"not a directory").unwrap();
    let output = compile_plan(dir.path(), "Qwen/Qwen3.5-4B-Base", "4b-base").output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

fn create_items_db(path: &Path) {
    SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(path.to_path_buf()), false)
        .unwrap()
        .execute_raw_setup(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
             INSERT INTO items VALUES (1, 'hydrofoil');",
        )
        .unwrap();
}

fn minimal_valid_cartridge_json(model_family: &str) -> String {
    json!({
        "header": {
            "magic": "PORTIA_V2_CART", "isa_version": 2, "model_family": model_family,
            "hidden_dim": 1024, "base_intermediate_size": 3584, "widened_slots": 128
        },
        "model_id": model_family, "base_intermediate_size": 3584, "widened_slots": 128,
        "banks": { "OrientTrunk": { "22": [{
            "slot_lo": 3584, "slot_hi": 3585,
            "w_gate": [vec![0.0; 1024]], "w_up": [vec![0.0; 1024]], "w_down": vec![vec![0.0]; 1024]
        }]}}
    })
    .to_string()
}

fn build_synthetic_fresh_clone(clone_root: &Path, sentinel: Option<&Path>) -> PathBuf {
    for sub in ["scripts", "artifacts", "bin"] {
        std::fs::create_dir_all(clone_root.join(sub)).unwrap();
    }
    std::fs::write(
        clone_root.join("pyproject.toml"),
        "[project]\nname = \"p\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    std::fs::write(clone_root.join("uv.lock"), "version = 1\n").unwrap();
    std::fs::write(
        clone_root.join("scripts/portia_qwen_stdio_worker.py"),
        STUB_STDIO_WORKER_PY,
    )
    .unwrap();
    std::fs::write(
        clone_root.join("artifacts/portia_v3_unified_cartridge_08b_base.json"),
        minimal_valid_cartridge_json("Qwen/Qwen3.5-0.8B-Base"),
    )
    .unwrap();

    let marker_line = sentinel
        .map(|s| format!("echo FIRST_BOOT_VENV_USED > {:?}\n", s))
        .unwrap_or_default();
    let fake_uv = clone_root.join("bin/uv");
    write_executable(
        &fake_uv,
        &format!(
            "#!/usr/bin/env sh\nset -eu\necho \"Resolved 42 packages (NOISY_UV_STDOUT_BANNER)\"\necho \"Installed transformers==5.0.0\" >&2\nmkdir -p .venv/bin\ncat > .venv/bin/python <<'PYEOF'\n#!/usr/bin/env sh\nif [ \"${{1:-}}\" = \"-c\" ]; then exit 0; fi\n{marker_line}exec python3 \"$@\"\nPYEOF\nchmod +x .venv/bin/python\n"
        ),
    );
    clone_root.join("bin")
}

#[test]
fn out_of_repo_cwd_and_fresh_clone_uv_sync_keep_rpc_stdout_pure_and_use_newly_synced_venv() {
    let sandbox = tempfile::tempdir().unwrap();
    let unrelated_cwd = sandbox.path().join("completely_unrelated_cwd");
    std::fs::create_dir_all(&unrelated_cwd).unwrap();
    create_items_db(&unrelated_cwd.join("project.sqlite"));

    let sentinel = sandbox.path().join("venv_invoked.txt");
    let clone_root = sandbox.path().join("fresh_macos_clone");
    let fake_bin_dir = build_synthetic_fresh_clone(&clone_root, Some(&sentinel));

    // Place binary 4 directory levels deep (`target/aarch64-apple-darwin/release/portia-cli`).
    let installed_dir = clone_root.join("target/aarch64-apple-darwin/release");
    std::fs::create_dir_all(&installed_dir).unwrap();
    let installed_exe = installed_dir.join("portia-cli");
    std::fs::copy(env!("CARGO_BIN_EXE_portia-cli"), &installed_exe).unwrap();

    let synced_venv_py = clone_root.join(".venv/bin/python");
    assert!(
        !synced_venv_py.exists(),
        "fresh clone must start without .venv/bin/python"
    );

    let path_with_fake_uv = format!(
        "{}:{}",
        fake_bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );

    // 1. `portia-cli rpc --stdio` from `unrelated_cwd` with NO `.venv` yet: `uv sync` stdout MUST NOT
    //    leak onto JSON-RPC stdout, and `session.open` MUST spawn `<clone_root>/.venv/bin/python`!
    let mut rpc_child = Command::new(&installed_exe)
        .args(["rpc", "--stdio", "--default-model", "0.8b-base"])
        .current_dir(&unrelated_cwd)
        .env("PATH", &path_with_fake_uv)
        .env_remove("PORTIA_HOME")
        .env_remove("PORTIA_PYTHON")
        .env_remove("PORTIA_WORKER_SCRIPT")
        .env_remove("PORTIA_CARTRIDGE_JSON")
        .env_remove("VIRTUAL_ENV")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn installed portia-cli rpc --stdio from unrelated CWD");

    let mut rpc_stdin = rpc_child.stdin.take().unwrap();
    let mut rpc_stdout = BufReader::new(rpc_child.stdout.take().unwrap());
    let mut rpc = |id: u64, method: &str, params: Value| -> Value {
        let req = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .unwrap();
        writeln!(rpc_stdin, "{req}").unwrap();
        rpc_stdin.flush().unwrap();
        let mut line = String::new();
        assert!(rpc_stdout.read_line(&mut line).unwrap() > 0, "EOF on {method}");
        serde_json::from_str::<Value>(line.trim())
            .unwrap_or_else(|e| panic!("RPC stdout corrupted on {method}: {line:?} ({e})"))
    };

    assert_eq!(rpc(1, "ping", json!({}))["result"]["pong"], json!(true));

    // Raw relative `db` or `cartridge` on the JSON-RPC wire must fail closed with `-32602` Invalid Params:
    let rel_db_resp = rpc(
        2,
        "session.open",
        json!({
            "db": "project.sqlite",
            "cartridge": "none"
        }),
    );
    assert_eq!(
        rel_db_resp["error"]["code"],
        json!(-32602),
        "expected -32602 on relative wire db: {rel_db_resp}"
    );
    let rel_cart_resp = rpc(
        3,
        "session.open",
        json!({
            "db": unrelated_cwd.join("project.sqlite").display().to_string(),
            "cartridge": "artifacts/portia_v3_unified_cartridge_08b_base.json"
        }),
    );
    assert_eq!(
        rel_cart_resp["error"]["code"],
        json!(-32602),
        "expected -32602 on relative wire cartridge: {rel_cart_resp}"
    );

    // Canonical client paths succeed cleanly on `s-1` and bootstrap `<clone_root>/.venv/bin/python`:
    let open_resp = rpc(
        4,
        "session.open",
        json!({
            "db": unrelated_cwd.join("project.sqlite").display().to_string(),
            "cartridge": clone_root
                .join("artifacts/portia_v3_unified_cartridge_08b_base.json")
                .display()
                .to_string()
        }),
    );
    assert!(open_resp.get("error").is_none(), "{open_resp}");
    assert_eq!(open_resp["result"]["session_id"], json!("s-1"));
    assert!(synced_venv_py.is_file());
    assert_eq!(
        std::fs::read_to_string(&sentinel).unwrap().trim(),
        "FIRST_BOOT_VENV_USED"
    );

    let prompt_resp = rpc(
        5,
        "session.prompt",
        json!({ "session_id": "s-1", "prompt": "Inspect items." }),
    );
    assert_eq!(prompt_resp["result"]["status"], json!("completed"));
    let _ = rpc(6, "session.close", json!({ "session_id": "s-1" }));
    drop(rpc_stdin);
    let rpc_out = rpc_child.wait_with_output().unwrap();
    assert!(String::from_utf8_lossy(&rpc_out.stderr).contains("NOISY_UV_STDOUT_BANNER"));

    // 2. Delete `.venv/bin/python` + `sentinel` and verify `portia-cli run` from `unrelated_cwd`
    //    auto-discovers the worker script without mounting the frozen Base cartridge.
    std::fs::remove_file(&synced_venv_py).unwrap();
    std::fs::remove_file(&sentinel).unwrap();
    let run_trace = sandbox.path().join("run.jsonl");
    let run_out = Command::new(&installed_exe)
        .args([
            "run",
            "--db",
            "project.sqlite",
            "--model",
            "0.8b-base",
            "--prompt",
            "Count items.",
            "--trace-jsonl",
            run_trace.to_str().unwrap(),
        ])
        .current_dir(&unrelated_cwd)
        .env("PATH", &path_with_fake_uv)
        .env_remove("PORTIA_HOME")
        .env_remove("PORTIA_PYTHON")
        .env_remove("PORTIA_WORKER_SCRIPT")
        .env_remove("PORTIA_CARTRIDGE_JSON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap();
    assert!(
        run_out.status.success(),
        "{}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(&sentinel).unwrap().trim(),
        "FIRST_BOOT_VENV_USED"
    );
    assert!(String::from_utf8_lossy(&run_out.stdout).contains("hydrofoil"));
    let trace = std::fs::read_to_string(run_trace).unwrap();
    let trace: Vec<Value> = trace.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let end = trace.iter().find(|record| record["event"] == "task_end").unwrap();
    assert_eq!(end["receipt"]["provenance"]["cartridge_mounted"], false);
    assert!(trace.iter().any(|record| record["event"] == "turn"
        && record["settled_spans"].as_array().is_some_and(|spans| spans.len() == 5)));

}

#[test]
fn symlinked_exe_discovers_repo_assets_and_missing_scale_cartridge_reports_expected_artifact() {
    let sandbox = tempfile::tempdir().unwrap();
    let empty_cwd = sandbox.path().join("empty_cwd");
    std::fs::create_dir_all(&empty_cwd).unwrap();
    create_items_db(&empty_cwd.join("items.sqlite"));

    let clone_root = sandbox.path().join("portia_repo");
    let fake_bin_dir = build_synthetic_fresh_clone(&clone_root, None);
    let real_exe_dir = clone_root.join("target/release");
    std::fs::create_dir_all(&real_exe_dir).unwrap();
    let real_exe = real_exe_dir.join("portia-cli");
    std::fs::copy(env!("CARGO_BIN_EXE_portia-cli"), &real_exe).unwrap();

    let symlink_dir = sandbox.path().join("homebrew_bin");
    std::fs::create_dir_all(&symlink_dir).unwrap();
    let symlink_exe = symlink_dir.join("portia-cli");
    std::os::unix::fs::symlink(&real_exe, &symlink_exe).unwrap();

    let path_with_fake_uv = format!(
        "{}:{}",
        fake_bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let ok_out = Command::new(&symlink_exe)
        .args([
            "run",
            "--db",
            "items.sqlite",
            "--model",
            "0.8b-base",
            "--prompt",
            "Count items.",
        ])
        .current_dir(&empty_cwd)
        .env("PATH", &path_with_fake_uv)
        .env_remove("PORTIA_HOME")
        .env_remove("PORTIA_PYTHON")
        .env_remove("PORTIA_WORKER_SCRIPT")
        .env_remove("PORTIA_CARTRIDGE_JSON")
        .env_remove("VIRTUAL_ENV")
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_out.stderr)
    );

    let missing_9b = Command::new(&symlink_exe)
        .args([
            "run",
            "--db",
            "items.sqlite",
            "--model",
            "9b-base",
            "--prompt",
            "Count items.",
        ])
        .current_dir(&empty_cwd)
        .env("PORTIA_HOME", &clone_root)
        .env_remove("PORTIA_CARTRIDGE_JSON")
        .output()
        .unwrap();
    assert!(!missing_9b.status.success());
    let stderr_9b = String::from_utf8_lossy(&missing_9b.stderr);
    assert!(
        stderr_9b.contains("portia_v3_unified_cartridge_9b_base.json")
            && stderr_9b.contains("--cartridge none"),
        "expected helpful MissingCartridge hint for 9b-base, got: {stderr_9b}"
    );
}
