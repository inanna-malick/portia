use super::*;

fn write_mock_bf16_gate_worker_py(path: &Path) {
    let script = r#"import hashlib, json, os, pathlib, struct, sys

DTYPE_MODE = os.environ["MOCK_BF16_MODE"]

def f32_to_bf16_bytes(val):
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bias = 0x7FFF + ((b >> 16) & 1)
    return struct.pack("<H", ((b + bias) >> 16) & 0xFFFF)

def write_bf16_sidecar(out_path, seq_len, inspect_layers):
    bf16_mats = {"logits": [[0.5] * 256 for _ in range(seq_len)]}
    for lid in inspect_layers:
        bf16_mats[f"mlp_input.{lid}"] = [[0.125] * 8 for _ in range(seq_len)]
    header = {}
    body = bytearray()
    for name in sorted(bf16_mats.keys()):
        rows = bf16_mats[name]
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(f32_to_bf16_bytes(v))
        hi = len(body)
        header[name] = {"dtype": "BF16", "shape": [len(rows), len(rows[0])], "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        resp = {
            "status": "runtime_metadata",
            "provenance": {
                "requested_model": "Qwen/Qwen3-0.6B-Base",
                "resolved_model_family": "Qwen/Qwen3-0.6B-Base",
                "resolved_model_path": str(pathlib.Path(__file__).parent / "stock"),
                "cartridge_mounted": False,
                "actual_model_loaded": True,
                "device": "cuda:0",
                "dtype": "torch.bfloat16" if DTYPE_MODE != "missing_dtype" else None,
            },
            "available_banks": [],
            "executable_ready": True,
        }
    elif op in ("reset_session", "begin_task", "reset_task_state"):
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "reload_cartridge":
        cp = req.get("cartridge_path")
        is_mounted = bool(cp) and str(cp).lower() != "none"
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": is_mounted,
            "cartridge_sha256": req.get("expected_sha256") if is_mounted else None,
            "mounted_banks_sha256": req.get("expected_sha256") if is_mounted else None,
            "available_banks": [],
            "has_permanent_static": is_mounted,
        }
    elif op == "inspect_bf16_forward":
        tids = req.get("token_ids", [1, 2, 3, 4])
        assert all(0 <= token < 256 for token in tids), tids
        lids = req.get("inspect_layers", [0])
        rec = req.get("record_sidecar_out")
        res = req.get("restore_sidecar_path")
        if res:
            assert pathlib.Path(res).is_file(), f"missing restore_sidecar_path {res}"
        if rec:
            if DTYPE_MODE == "corrupt_sidecar":
                pathlib.Path(rec).write_bytes(b"not_valid_safetensors")
            else:
                write_bf16_sidecar(rec, max(1, len(tids)), lids)
        layers = {}
        for lid in lids:
            layers[str(lid)] = {
                "gate_max": -9.0,
                "gate_min": -10.5,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
        if DTYPE_MODE == "native_bf16":
            cdtype, nat = "bfloat16", True
        elif DTYPE_MODE == "emulated_bf16":
            cdtype, nat = "bfloat16", False
        elif DTYPE_MODE == "missing_dtype":
            cdtype, nat = None, None
        elif DTYPE_MODE == "corrupt_sidecar":
            cdtype, nat = "bfloat16", True
        else:
            raise RuntimeError(f"unknown DTYPE_MODE {DTYPE_MODE}")
        resp = {
            "status": "inspected_bf16_forward",
            "layers": layers,
            "next_token_top_logits": [{"token_id": 0, "logit": 0.5}],
            "full_logits_sha256": hashlib.sha256(struct.pack("<f", 0.5) * (256 * len(tids))).hexdigest(),
            "full_logits_linf": 0.5,
            "argmax_token_id": 0,
            "compute_dtype": cdtype,
            "native_bf16_supported": nat,
        }
    else:
        resp = {"status": "error", "message": f"unexpected op {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    fs::write(path, script).expect("write mock_bf16_gate_worker.py");
}

#[test]
fn test_b_wsm_bf16_gate_native_emulated_and_missing_dtype_qualification() {
    let tmp = tempfile::tempdir().expect("create bf16-gate tempdir");
    let mock_py = tmp.path().join("mock_bf16_worker.py");
    write_synthetic_qwen3_checkpoint_metadata(&tmp.path().join("stock"));
    write_mock_bf16_gate_worker_py(&mock_py);

    let silent_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 18,
                w_gate: vec![vec![0.0; 8], vec![0.0; 8]],
                w_up: vec![vec![0.0; 8], vec![0.0; 8]],
                w_down: vec![vec![0.0, 0.0]; 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let cart_path = tmp.path().join("silent_cart.json");
    fs::write(
        &cart_path,
        silent_cart.to_json_compact().expect("serialize silent_cart"),
    )
    .expect("write silent_cart.json");

    let profile = portia_arch::model_identity::ResolvedStopProfile::from_checkpoint(
        Some(&tmp.path().join("stock")), None, None,
        portia_arch::model_identity::RoleBoundaryRequirement::StopTokensOnly,
    ).unwrap();
    let prefixes = default_live_bf16_background_prefixes(16, &profile).unwrap();
    let thresholds = Bf16SilenceGateThresholds::default();

    let spawn_mode = |mode: &str| -> StdioQwenWorkerClient {
        StdioQwenWorkerClient::spawn_shell(&format!(
            "MOCK_BF16_MODE={mode} exec python3 -u {:?}",
            mock_py.display()
        ))
        .expect("spawn mock bf16 worker")
    };

    // `[control]` Hardware-native BF16 (`compute_dtype = "bfloat16"`, `native_bf16_supported = true`)
    // passes with `qualification_tier == "qualified_bf16"`.
    let mut w_native = spawn_mode("native_bf16");
    let rep_native = run_live_worker_bf16_silence_gate(
        &mut w_native,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions::default(),
    )
    .expect("native bf16 gate");
    assert!(rep_native.gate_holds);
    assert_eq!(rep_native.compute_dtype, "bfloat16");
    assert_eq!(rep_native.qualification_tier, "qualified_bf16");

    // `[witness 1]` Emulated BF16 (`compute_dtype = "bfloat16"`, `native_bf16_supported = false`)
    // WITHOUT `--allow-fp16-dev` fails closed (`gate_holds == false`, `"unqualified_emulated_bf16"`),
    // both via library API and CLI subprocess!
    let mut w_emu_strict = spawn_mode("emulated_bf16");
    let rep_emu_strict = run_live_worker_bf16_silence_gate(
        &mut w_emu_strict,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions::default(),
    )
    .expect("emulated bf16 strict gate report");
    assert!(
        !rep_emu_strict.gate_holds,
        "emulated bf16 without --allow-fp16-dev MUST fail closed"
    );
    assert_eq!(rep_emu_strict.compute_dtype, "bfloat16");
    assert_eq!(
        rep_emu_strict.qualification_tier,
        "unqualified_emulated_bf16"
    );

    let cli_emu_reject_json = tmp.path().join("cli_emu_reject.json");
    let cli_emu_reject = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "emulated_bf16")
        .args([

            "bf16-gate",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--cartridge",
            cart_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            cli_emu_reject_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate emulated strict");
    assert!(
        !cli_emu_reject.status.success(),
        "CLI wsm bf16-gate must exit non-zero on emulated bf16 without --allow-fp16-dev"
    );
    assert!(
        cli_emu_reject_json.is_file(), "missing BF16 report: {}",
        String::from_utf8_lossy(&cli_emu_reject.stderr)
    );
    let cli_emu_rej_val: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&cli_emu_reject_json).expect("read cli_emu_reject.json"),
    )
    .expect("parse cli_emu_reject.json");
    assert_eq!(cli_emu_rej_val["gate_holds"].as_bool(), Some(false));
    assert_eq!(
        cli_emu_rej_val["qualification_tier"].as_str(),
        Some("unqualified_emulated_bf16")
    );

    // `[witness 2]` Emulated BF16 WITH `--allow-fp16-dev` succeeds with `"diagnostic_emulated_bf16"`.
    let cli_emu_dev_json = tmp.path().join("cli_emu_dev.json");
    let cli_emu_dev = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "emulated_bf16")
        .args([

            "bf16-gate",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--cartridge",
            cart_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--allow-fp16-dev",
            "--out-json",
            cli_emu_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate emulated --allow-fp16-dev");
    assert!(
        cli_emu_dev.status.success(),
        "CLI wsm bf16-gate --allow-fp16-dev failed on emulated bf16:\nstderr:\n{}",
        String::from_utf8_lossy(&cli_emu_dev.stderr)
    );
    let cli_emu_dev_val: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&cli_emu_dev_json).expect("read cli_emu_dev.json"),
    )
    .expect("parse cli_emu_dev.json");
    assert_eq!(cli_emu_dev_val["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        cli_emu_dev_val["qualification_tier"].as_str(),
        Some("diagnostic_emulated_bf16")
    );

    // `[witness 3]` Missing `"compute_dtype": null` fails closed (`"unqualified_missing_dtype"`)
    // even when `allow_fp16_dev == true`!
    for allow_dev in [false, true] {
        let mut w_missing = spawn_mode("missing_dtype");
        let rep_missing = run_live_worker_bf16_silence_gate(
            &mut w_missing,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions { allow_fp16_dev: allow_dev, ..Default::default() },
        )
        .expect("missing dtype gate report");
        assert!(
            !rep_missing.gate_holds,
            "missing compute_dtype MUST fail closed (allow_fp16_dev={allow_dev})"
        );
        assert_eq!(
            rep_missing.qualification_tier,
            "unqualified_missing_dtype",
            "missing compute_dtype must report unqualified_missing_dtype"
        );
    }

    // `[witness 4]` Corrupt sidecar (`sidecar_bf16_max_abs_diff` fails on `"logits"`) MUST fail
    // closed (`Err`), never silently falling back to top-k logits!
    let mut w_corrupt = spawn_mode("corrupt_sidecar");
    assert!(
        run_live_worker_bf16_silence_gate(
            &mut w_corrupt,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
        .is_err(),
        "corrupt BF16 logits sidecar must return Err rather than falling back to top-k logits"
    );
}
