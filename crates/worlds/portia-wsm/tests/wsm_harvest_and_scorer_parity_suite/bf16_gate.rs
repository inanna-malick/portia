use super::*;

fn write_mock_bf16_gate_worker_py(path: &Path) {
    let script = r#"import hashlib, json, os, pathlib, struct, sys

MODE = os.environ["MOCK_BF16_MODE"]
inspect_call_count = 0

def f32_to_bf16_bytes(val):
    if val != val:
        return struct.pack("<H", 0x7FC0)
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    bias = 0x7FFF + ((b >> 16) & 1)
    return struct.pack("<H", ((b + bias) >> 16) & 0xFFFF)

def write_bf16_sidecar(out_path, seq_len, inspect_layers, inject_nan_logits=False):
    logits = [[0.5] * 256 for _ in range(seq_len)]
    if inject_nan_logits:
        logits[0][3] = float("nan")
    bf16_mats = {"logits": logits}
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
                "device": "cpu",
                "dtype": "torch.bfloat16",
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
        inspect_call_count += 1
        tids = req.get("token_ids", [1, 2, 3, 4])
        assert all(0 <= token < 256 for token in tids), tids
        lids = req.get("inspect_layers", [0])
        rec = req.get("record_sidecar_out")

        if rec:
            if MODE == "missing_both_sidecars":
                pass
            elif MODE == "missing_active_sidecar" and inspect_call_count > 16:
                pass
            elif MODE == "nan_in_logits_sidecar":
                write_bf16_sidecar(rec, max(1, len(tids)), lids, inject_nan_logits=True)
            else:
                write_bf16_sidecar(rec, max(1, len(tids)), lids, inject_nan_logits=False)

        layers = {
            str(lid): {
                "gate_max": -9.0,
                "gate_min": -10.5,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
            for lid in lids
        }

        if MODE == "all_native_true":
            cdtype, nat = "bfloat16", True
        elif MODE == "unverified_none":
            cdtype, nat = "bfloat16", None
        elif MODE == "partial_none_on_last_reply":
            cdtype = "bfloat16"
            nat = None if inspect_call_count >= 48 else True
        elif MODE == "partial_missing_dtype_on_last_reply":
            cdtype = None if inspect_call_count >= 48 else "bfloat16"
            nat = True
        elif MODE in ("missing_both_sidecars", "missing_active_sidecar", "nan_in_logits_sidecar"):
            cdtype, nat = "bfloat16", True
        else:
            raise RuntimeError(f"unknown MOCK_BF16_MODE {MODE}")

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
fn test_b1_b2_wsm_bf16_gate_unverified_qualification_and_missing_or_nan_sidecars() {
    let tmp = tempfile::tempdir().expect("create bf16-gate tempdir");
    let mock_py = tmp.path().join("mock_bf16_worker.py");
    write_harvest_qwen3_metadata(&tmp.path().join("stock"), true);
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

    // `(b)(1)` `[control]` `Some(true)` on ALL replies yields `"qualified_bf16"` without `--allow-fp16-dev`:
    let mut w_all_true = spawn_mode("all_native_true");
    let rep_all_true = run_live_worker_bf16_silence_gate(
        &mut w_all_true,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions::default(),
    )
    .expect("all_native_true gate");
    assert!(rep_all_true.gate_holds);
    assert_eq!(rep_all_true.qualification_tier, "qualified_bf16");

    // `[witness 1a]` `("bfloat16", None)` fails closed (`"unqualified_unverified_bf16"`) without
    // `--allow-fp16-dev` and stamps `"diagnostic_unverified_bf16"` with `--allow-fp16-dev`!
    // `[witness 1b]` Partial `None` on a single reply (`partial_none_on_last_reply`) ALSO downgrades
    // from `"qualified_bf16"` to `"unqualified_unverified_bf16"` / `"diagnostic_unverified_bf16"`!
    for mode in ["unverified_none", "partial_none_on_last_reply"] {
        let mut w_strict = spawn_mode(mode);
        let rep_strict = run_live_worker_bf16_silence_gate(
            &mut w_strict,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
        .expect("strict unverified bf16 report");
        assert!(
            !rep_strict.gate_holds,
            "{mode}: unverified bf16 without --allow-fp16-dev MUST fail closed"
        );
        assert_eq!(
            rep_strict.qualification_tier,
            "unqualified_unverified_bf16",
            "{mode}: strict qualification_tier mismatch"
        );

        let mut w_dev = spawn_mode(mode);
        let rep_dev = run_live_worker_bf16_silence_gate(
            &mut w_dev,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
        )
        .expect("dev unverified bf16 report");
        assert!(
            rep_dev.gate_holds,
            "{mode}: unverified bf16 with allow_fp16_dev=true must hold"
        );
        assert_eq!(
            rep_dev.qualification_tier,
            "diagnostic_unverified_bf16",
            "{mode}: dev qualification_tier must be diagnostic_unverified_bf16, never qualified_bf16"
        );
    }

    // CLI subprocess parity for `("bfloat16", None)` without vs with `--allow-fp16-dev`:
    let cli_rej_json = tmp.path().join("cli_unverified_rej.json");
    let cli_rej = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "unverified_none")
        .args([

            "bf16-gate",
            "--model",
            "Qwen/Qwen3-0.6B-Base",
            "--cartridge",
            cart_path.to_str().expect("utf-8"),
            "--num-prefixes",
            "16",
            "--out-json",
            cli_rej_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate unverified strict");
    assert!(!cli_rej.status.success());
    let cli_rej_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(&cli_rej_json).expect("read cli_rej_json"))
            .expect("parse cli_rej_json");
    assert_eq!(cli_rej_doc["gate_holds"].as_bool(), Some(false));
    assert_eq!(
        cli_rej_doc["qualification_tier"].as_str(),
        Some("unqualified_unverified_bf16")
    );

    let cli_dev_json = tmp.path().join("cli_unverified_dev.json");
    let cli_dev = Command::new(portia_lab_bin())
        .env("PORTIA_WORKER_SCRIPT", &mock_py)
        .env("MOCK_BF16_MODE", "unverified_none")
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
            cli_dev_json.to_str().expect("utf-8"),
        ])
        .output()
        .expect("run cli bf16-gate unverified dev");
    assert!(
        cli_dev.status.success(),
        "cli bf16-gate --allow-fp16-dev failed:\nstderr:\n{}",
        String::from_utf8_lossy(&cli_dev.stderr)
    );
    let cli_dev_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(&cli_dev_json).expect("read cli_dev_json"))
            .expect("parse cli_dev_json");
    assert_eq!(cli_dev_doc["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        cli_dev_doc["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );

    // Partial missing `compute_dtype` on a single reply MUST fail closed even with `allow_fp16_dev`:
    let mut w_partial_dt = spawn_mode("partial_missing_dtype_on_last_reply");
    let res_partial_dt = run_live_worker_bf16_silence_gate(
        &mut w_partial_dt,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
    );
    assert!(
        !res_partial_dt.is_ok_and(|r| r.gate_holds),
        "missing compute_dtype on any InspectBf16ForwardReply MUST fail closed"
    );

    // `(b)(2)` `[witness]` Missing both logits sidecars, missing active sidecar, or `NaN` in
    // `logits` sidecar MUST fail closed (`Err`), never falling back to `linf`/`top_logits` or `0.0.max(NaN)`!
    for bad_sc_mode in [
        "missing_both_sidecars",
        "missing_active_sidecar",
        "nan_in_logits_sidecar",
    ] {
        let mut w_bad = spawn_mode(bad_sc_mode);
        let res_bad = run_live_worker_bf16_silence_gate(
            &mut w_bad,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
        );
        assert!(
            res_bad.is_err(),
            "{bad_sc_mode}: bf16-gate MUST return Err rather than silently passing ({res_bad:?})"
        );
    }
}

fn qwen3_special_token_piece(token_id: usize) -> Option<&'static str> {
    match token_id {
        151_643 => Some("<|endoftext|>"),
        151_644 => Some("<|im_start|>"),
        151_645 => Some("<|im_end|>"),
        151_646 => Some("<|object_ref_start|>"),
        151_647 => Some("<|object_ref_end|>"),
        151_648 => Some("<|box_start|>"),
        151_649 => Some("<|box_end|>"),
        151_650 => Some("<|quad_start|>"),
        151_651 => Some("<|quad_end|>"),
        151_652 => Some("<|vision_start|>"),
        151_653 => Some("<|vision_end|>"),
        151_654 => Some("<|vision_pad|>"),
        151_655 => Some("<|image_pad|>"),
        151_656 => Some("<|video_pad|>"),
        151_657 => Some("<tool_call>"),
        151_658 => Some("</tool_call>"),
        151_659 => Some("<|fim_prefix|>"),
        151_660 => Some("<|fim_middle|>"),
        151_661 => Some("<|fim_suffix|>"),
        151_662 => Some("<|fim_pad|>"),
        151_663 => Some("<|repo_name|>"),
        151_664 => Some("<|file_sep|>"),
        151_665 => Some("<tool_response>"),
        151_666 => Some("</tool_response>"),
        151_667 => Some("<think>"),
        151_668 => Some("</think>"),
        _ => None,
    }
}

fn push_json_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

fn build_full_qwen3_tokenizer_json() -> &'static str {
    static TOK_JSON: OnceLock<String> = OnceLock::new();
    TOK_JSON.get_or_init(|| {
        let mut direct = [false; 256];
        direct[33..=126].fill(true);
        direct[161..=172].fill(true);
        direct[174..=255].fill(true);
        let mut byte_chars = ['\0'; 256];
        let mut extra = 0_u32;
        for (b, (&is_direct, dst)) in direct.iter().zip(byte_chars.iter_mut()).enumerate() {
            *dst = if is_direct {
                char::from_u32(b as u32).expect("valid latin-1")
            } else {
                let c = char::from_u32(256 + extra).expect("valid BMP");
                extra += 1;
                c
            };
        }

        let mut out = String::with_capacity(3_000_000);
        out.push_str(r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":["#);
        let mut first_added = true;
        for tid in 151_643..=151_668 {
            let piece = qwen3_special_token_piece(tid).expect("special piece");
            if !first_added {
                out.push(',');
            }
            first_added = false;
            let _ = write!(out, r#"{{"id":{tid},"content":"#);
            push_json_escaped_str(&mut out, piece);
            out.push_str(
                r#","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#,
            );
        }
        out.push_str(
            r#"],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
        );
        for tid in 0..PHYS_VOCAB {
            if tid > 0 {
                out.push(',');
            }
            if let Some(&byte_ch) = byte_chars.get(tid) {
                let mut tmp = [0_u8; 4];
                push_json_escaped_str(&mut out, byte_ch.encode_utf8(&mut tmp));
                let _ = write!(out, ":{tid}");
            } else if let Some(special) = qwen3_special_token_piece(tid) {
                push_json_escaped_str(&mut out, special);
                let _ = write!(out, ":{tid}");
            } else {
                let _ = write!(out, r#""tok_{tid:06}":{tid}"#);
            }
        }
        out.push_str(r#"},"merges":[]}}"#);
        out
    })
}

/// Write a full-vocab (`151,936`, preserving Qwen3 FIM rows `151659..=151664`) 2-layer `d = 64`
/// synthetic Qwen3 checkpoint where:
/// - `dim 31 = +4.0` is an active carrier across all background tokens,
/// - `dim 63 = 0.0` is a strictly dead coordinate across all background tokens (`q_final[*][63] == 0`),
/// - token `500` (outside `build_silent_prefixes`) has `embed[500][31] = -4.0, embed[500][1] = +4.0`.
fn write_physical_qwen3_ckpt_for_bf16_gate(dir: &Path) -> Vec<f32> {
    fs::create_dir_all(dir).expect("create physical bf16 checkpoint dir");
    let cfg = serde_json::json!({
        "_name_or_path": "custom/qwen3-base",
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": QWEN3_EOS_ENDOFTEXT,
        "eos_token_id": [QWEN3_IM_END, QWEN3_EOS_ENDOFTEXT],
        "head_dim": PHYS_HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": PHYS_D,
        "initializer_range": 0.02,
        "intermediate_size": PHYS_M,
        "max_position_embeddings": 2048,
        "max_window_layers": PHYS_LAYERS,
        "model_type": "qwen3",
        "num_hidden_layers": PHYS_LAYERS,
        "num_attention_heads": PHYS_Q_HEADS,
        "num_key_value_heads": PHYS_KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": null,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": PHYS_VOCAB,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
    )
    .expect("write config.json");
    fs::write(
        dir.join("tokenizer.json"),
        build_full_qwen3_tokenizer_json().as_bytes(),
    )
    .expect("write tokenizer.json");
    fs::write(
        dir.join("tokenizer_config.json"),
        br#"{"tokenizer_class":"Qwen2Tokenizer","eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}"#,
    )
    .expect("write tokenizer_config.json");

    let mut embed = vec![0.0_f32; PHYS_VOCAB * PHYS_D];
    for v in 0..PHYS_VOCAB {
        let row = &mut embed[v * PHYS_D..(v + 1) * PHYS_D];
        row[31] = 4.0;
        row[2 + (v % 16)] = 0.0625;
    }
    let tok500 = &mut embed[500 * PHYS_D..501 * PHYS_D];
    tok500.fill(0.0);
    tok500[1] = 4.0;
    tok500[31] = -4.0;
    let stock_tok500_row = tok500.to_vec();

    let q_rows = PHYS_Q_HEADS * PHYS_HEAD_DIM;
    let kv_rows = PHYS_KV_HEADS * PHYS_HEAD_DIM;
    let embed_bytes = encode_bf16_f32_slice(&embed);
    let unit_d = encode_bf16_f32_slice(&[1.0_f32; PHYS_D]);
    let unit_hd = encode_bf16_f32_slice(&[1.0_f32; PHYS_HEAD_DIM]);
    let zero_q = encode_bf16_f32_slice(&vec![0.0_f32; q_rows * PHYS_D]);
    let zero_kv = encode_bf16_f32_slice(&vec![0.0_f32; kv_rows * PHYS_D]);
    let zero_o = encode_bf16_f32_slice(&vec![0.0_f32; PHYS_D * q_rows]);
    let zero_mlp = encode_bf16_f32_slice(&vec![0.0_f32; PHYS_M * PHYS_D]);

    let mut tensors: Vec<(String, Vec<usize>, &[u8])> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![PHYS_VOCAB, PHYS_D],
            &embed_bytes,
        ),
        ("model.norm.weight".into(), vec![PHYS_D], &unit_d),
    ];
    for l in 0..PHYS_LAYERS {
        let pfx = format!("model.layers.{l}");
        tensors.push((format!("{pfx}.input_layernorm.weight"), vec![PHYS_D], &unit_d));
        tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![PHYS_D],
            &unit_d,
        ));
        tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![PHYS_HEAD_DIM],
            &unit_hd,
        ));
        tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![PHYS_HEAD_DIM],
            &unit_hd,
        ));
        tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_rows, PHYS_D],
            &zero_q,
        ));
        tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![kv_rows, PHYS_D],
            &zero_kv,
        ));
        tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![kv_rows, PHYS_D],
            &zero_kv,
        ));
        tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![PHYS_D, q_rows],
            &zero_o,
        ));
        tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![PHYS_M, PHYS_D],
            &zero_mlp,
        ));
        tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![PHYS_M, PHYS_D],
            &zero_mlp,
        ));
        tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![PHYS_D, PHYS_M],
            &zero_mlp,
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid TensorView"),
            )
        })
        .collect();
    let metadata = HashMap::from([("format".to_string(), "pt".to_string())]);
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, Some(metadata)).expect("serialize physical safetensors"),
    )
    .expect("write physical model.safetensors");
    stock_tok500_row
}

#[test]
fn test_b3_wsm_bf16_gate_native_only_and_vocab_patches_physical_checkpoint_verification() {
    let tmp = tempfile::tempdir().expect("create physical bf16-gate tempdir");
    let ckpt_dir = tmp.path().join("phys_qwen3_ckpt");
    let stock_tok500 = write_physical_qwen3_ckpt_for_bf16_gate(&ckpt_dir);

    // 1. Native-only (`widened_slots == 0`, `native_slot_replacements` on Layer 0, slot 16):
    //    - `[control]` Silent deep reverse-biased native replacement (`gate[31] = -32.0`, `silu_bf16 == 0.0`)
    //      passes `wsm bf16-gate --allow-fp16-dev`.
    //    - `[witness]` Active logit-perturbing native replacement (`gate[31] = +4.0`, `up[31] = +4.0`,
    //      `down_cols[1] = +8.0`) fails closed (`!status.success()`, `gate_holds == false`).
    let build_native_only_bytes = |active_perturb: bool| -> Vec<u8> {
        let base_manifest = WireCartridgeManifestJson {
            model_id: Some("custom/qwen3-base".into()),
            base_intermediate_size: PHYS_M,
            widened_slots: 0,
            ..Default::default()
        };
        let mut doc = serde_json::to_value(&base_manifest).expect("manifest json");
        let mut gate = vec![0.0_f32; PHYS_D];
        let mut up = vec![0.0_f32; PHYS_D];
        let mut down = vec![0.0_f32; PHYS_D];
        if active_perturb {
            gate[31] = 4.0;
            up[31] = 4.0;
            down[1] = 8.0;
        } else {
            gate[31] = -32.0;
            up[63] = 0.5;
            down[63] = 0.25;
        }
        doc["native_slot_replacements"] = serde_json::json!([{
            "layer_index": 0,
            "slot_indices": [16],
            "gate_rows": gate,
            "up_rows": up,
            "down_cols": down,
        }]);
        serde_json::to_vec(&doc).expect("encode native-only manifest")
    };

    let native_silent_path = tmp.path().join("native_only_silent.json");
    fs::write(&native_silent_path, build_native_only_bytes(false)).expect("write native silent");
    let native_active_path = tmp.path().join("native_only_active.json");
    fs::write(&native_active_path, build_native_only_bytes(true)).expect("write native active");

    // 2. `vocab_patches` manifest (`widened_slots == 2` silent widened diode + `vocab_patches` on token `500`,
    //    where the Python Qwen worker ignores `vocab_patches` so ONLY physical checkpoint verification
    //    detects active `vocab_patches` logit perturbations):
    let build_vocab_patch_bytes = |active_perturb: bool| -> Vec<u8> {
        let mut silent_gate = vec![0.0_f32; PHYS_D];
        silent_gate[31] = -32.0;
        let silent_up = vec![0.0_f32; PHYS_D];
        let silent_down = vec![vec![0.0_f32; 2]; PHYS_D];

        let mut patched_row = stock_tok500.clone();
        if active_perturb {
            patched_row[31] = 16.0;
        } else {
            // Non-zero delta strictly in dead coordinate `63` (`ctrl_final[*][63] == 0.0`):
            patched_row[63] = 0.5;
        }

        let manifest = WireCartridgeManifestJson {
            model_id: Some("custom/qwen3-base".into()),
            base_intermediate_size: PHYS_M,
            widened_slots: 2,
            permanent_static: BTreeMap::from([(
                LayerIndex::new(0),
                vec![WireSlotEntryJson {
                    slot_lo: PHYS_M,
                    slot_hi: PHYS_M + 2,
                    w_gate: vec![silent_gate.clone(), silent_gate],
                    w_up: vec![silent_up.clone(), silent_up],
                    w_down: silent_down,
                    ..Default::default()
                }],
            )]),
            vocab_patches: vec![WireVocabChannelPatchJson {
                label: "tok_500_patch".into(),
                token_id: 500,
                token_str: "tok_000500".into(),
                donor_token_id: 501,
                embed_row: patched_row,
                unembed_row: None,
            }],
            ..Default::default()
        };
        serde_json::to_vec(&manifest).expect("encode vocab_patches manifest")
    };

    let vocab_silent_path = tmp.path().join("vocab_patch_silent.json");
    fs::write(&vocab_silent_path, build_vocab_patch_bytes(false)).expect("write vocab silent");
    let vocab_active_path = tmp.path().join("vocab_patch_active.json");
    fs::write(&vocab_active_path, build_vocab_patch_bytes(true)).expect("write vocab active");

    let run_cli_gate = |label: &str, cart: &Path| -> (bool, serde_json::Value, String) {
        let out_json = tmp.path().join(format!("{label}_out.json"));
        let out = Command::new(portia_lab_bin())
            .env("PORTIA_DEVICE", "cpu")
            .env("PORTIA_DTYPE", "bfloat16")
            .args([

                "bf16-gate",
                "--model",
                ckpt_dir.to_str().expect("utf-8"),
                "--model-family",
                "custom/qwen3-base",
                "--cartridge",
                cart.to_str().expect("utf-8"),
                "--num-prefixes",
                "16",
                "--allow-fp16-dev",
                "--out-json",
                out_json.to_str().expect("utf-8"),
            ])
            .output()
            .expect("spawn wsm bf16-gate");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let val = fs::read(&out_json)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(serde_json::Value::Null);
        (out.status.success(), val, stderr)
    };

    let (nat_ok, nat_ok_json, nat_ok_err) = run_cli_gate("native_silent", &native_silent_path);
    assert!(
        nat_ok,
        "silent native-only (`widened_slots == 0`) bf16-gate failed under --allow-fp16-dev:\n{nat_ok_err}"
    );
    assert_eq!(nat_ok_json["gate_holds"].as_bool(), Some(true));
    assert_eq!(
        nat_ok_json["qualification_tier"].as_str(),
        Some("diagnostic_unverified_bf16")
    );

    let (nat_bad, nat_bad_json, _) = run_cli_gate("native_active", &native_active_path);
    assert!(
        !nat_bad,
        "active logit-perturbing native-only (`widened_slots == 0`) MUST fail closed: {nat_bad_json}"
    );
    if nat_bad_json.is_object() {
        assert_eq!(nat_bad_json["gate_holds"].as_bool(), Some(false));
        assert!(
            nat_bad_json["max_abs_logit_diff"]
                .as_f64()
                .is_some_and(|d| d > 0.05),
            "expected physical max_abs_logit_diff > 0.05 on active native edit, got {nat_bad_json}"
        );
    }

    let (voc_ok, voc_ok_json, voc_ok_err) = run_cli_gate("vocab_silent", &vocab_silent_path);
    assert!(
        voc_ok,
        "silent vocab_patches bf16-gate failed under --allow-fp16-dev:\n{voc_ok_err}"
    );
    assert_eq!(voc_ok_json["gate_holds"].as_bool(), Some(true));

    let (voc_bad, voc_bad_json, _) = run_cli_gate("vocab_active", &vocab_active_path);
    assert!(
        !voc_bad,
        "active logit-perturbing vocab_patches MUST fail closed via physical checkpoint gate: {voc_bad_json}"
    );
    if voc_bad_json.is_object() {
        assert_eq!(voc_bad_json["gate_holds"].as_bool(), Some(false));
        assert!(
            voc_bad_json["max_abs_logit_diff"]
                .as_f64()
                .is_some_and(|d| d > 0.05),
            "expected physical max_abs_logit_diff > 0.05 on active vocab_patches, got {voc_bad_json}"
        );
    }
}
