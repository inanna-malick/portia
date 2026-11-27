use super::*;
use half::bf16;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
    ExportSafetensorsOptions,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

fn bf16_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f64(v).to_le_bytes());
    }
    out
}

fn write_tiny_qwen3_checkpoint(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let d = 8usize;
    let m = 16usize;
    let vocab = 32usize;
    let n_q = 2usize;
    let n_kv = 1usize;
    let hd = 4usize;

    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "hidden_size": d,
        "intermediate_size": m,
        "num_hidden_layers": 2,
        "vocab_size": vocab,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let embed: Vec<f64> = (0..vocab * d)
        .map(|i| (((i * 13 + 5) % 29) as f64 - 14.0) * 0.05)
        .collect();
    raw_tensors.push((
        "model.embed_tokens.weight".into(),
        vec![vocab, d],
        bf16_bytes(&embed),
    ));
    raw_tensors.push(("model.norm.weight".into(), vec![d], bf16_bytes(&vec![1.0; d])));

    for l in 0..2 {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((
            format!("{pfx}.input_layernorm.weight"),
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![hd],
            bf16_bytes(&vec![1.0; hd]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![hd],
            bf16_bytes(&vec![1.0; hd]),
        ));
        let mk_mat = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let vals: Vec<f64> = (0..rows * cols)
                .map(|i| (((i * 7 + salt + l * 3) % 19) as f64 - 9.0) * 0.03)
                .collect();
            bf16_bytes(&vals)
        };
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![n_q * hd, d],
            mk_mat(n_q * hd, d, 1),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![n_kv * hd, d],
            mk_mat(n_kv * hd, d, 2),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![n_kv * hd, d],
            mk_mat(n_kv * hd, d, 3),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![d, n_q * hd],
            mk_mat(d, n_q * hd, 4),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![m, d],
            mk_mat(m, d, 5),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![m, d],
            mk_mat(m, d, 6),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![d, m],
            mk_mat(d, m, 7),
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

#[test]
fn bf16_physical_gate_passes_silent_antipodal_diode_and_flags_leaky_edit() {
    let tmp = tempfile::tempdir().unwrap();
    let stock = tmp.path().join("stock");
    write_tiny_qwen3_checkpoint(&stock);

    let zw = tmp.path().join("zero_widen");
    export_zero_widen_checkpoint(&stock, &zw, NonZeroUsize::new(2).unwrap(), true).unwrap();

    let silent_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 18,
                w_gate: vec![vec![0.25; 8], vec![0.25; 8]],
                w_up: vec![vec![0.5; 8], vec![0.5; 8]],
                w_down: vec![[0.25, -0.25].to_vec(); 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let silent_json = tmp.path().join("silent.json");
    fs::write(&silent_json, silent_cart.to_json_compact().unwrap()).unwrap();
    let active_ok_dir = tmp.path().join("active_silent");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock,
        &silent_json,
        &active_ok_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            launch_options: portia_compiler::model_identity::WorkerLaunchOptions {
                allow_cartridge_model_mismatch: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();

    let report_ok = run_bf16_physical_gate(&stock, &zw, &active_ok_dir, None).unwrap();
    assert_eq!(report_ok.prefixes_checked, NUM_SILENT_PREFIXES);
    assert_eq!(report_ok.zero_widen_vs_stock.max_abs_logit_diff_vs_control, 0.0);
    assert_eq!(report_ok.zero_widen_vs_stock.pos0_exact_zero_fraction, 1.0);
    assert!(report_ok.gate_holds);

    let leaky_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 18,
                w_gate: vec![vec![2.0; 8], vec![2.0; 8]],
                w_up: vec![vec![2.0; 8], vec![2.0; 8]],
                w_down: vec![vec![2.0, 2.0]; 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let leaky_json = tmp.path().join("leaky.json");
    fs::write(&leaky_json, leaky_cart.to_json_compact().unwrap()).unwrap();
    let active_bad_dir = tmp.path().join("active_leaky");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock,
        &leaky_json,
        &active_bad_dir,
        &[],
        true,
        &ExportSafetensorsOptions {
            launch_options: portia_compiler::model_identity::WorkerLaunchOptions {
                allow_cartridge_model_mismatch: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();

    let report_bad = run_bf16_physical_gate(&stock, &zw, &active_bad_dir, None).unwrap();
    assert!(!report_bad.gate_holds);
    assert!(report_bad.active_vs_zero_widen.restored_input_direct_delta_l2 > 0.1);
    assert!(report_bad.active_vs_zero_widen.upstream_drift_mediated_l2 > 0.0);
}

#[test]
fn live_worker_bf16_silence_gate_isolates_direct_leakage_on_single_pid() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_worker.py");
    fs::write(
        &mock_py,
        r#"import json, os, pathlib, struct, sys
mounted = None
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        mounted = cp
        is_mounted = bool(cp)
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": is_mounted,
            "mounted_banks_sha256": req.get("expected_sha256") if is_mounted else None,
            "available_banks": [],
            "has_permanent_static": is_mounted,
        }
    elif op == "inspect_bf16_forward":
        leaky = mounted and "leaky" in str(mounted)
        rec = req.get("record_sidecar_out")
        res = req.get("restore_sidecar_path")
        if rec:
            seq_len = max(1, len(req.get("token_ids", [1])))
            val_bf16 = struct.pack("<f", 8.0 if leaky else 5.0)[2:4] * seq_len
            hdr = json.dumps({"logits": {"dtype": "BF16", "shape": [seq_len, 1], "data_offsets": [0, len(val_bf16)]}}).encode("utf-8")
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            pathlib.Path(rec).write_bytes(struct.pack("<Q", len(hdr)) + hdr + val_bf16)
        if res:
            assert pathlib.Path(res).is_file(), f"missing sidecar {res}"
        layers = {}
        for lid in req.get("inspect_layers", [0]):
            layers[str(lid)] = {
                "gate_max": 1.5 if leaky else -8.5,
                "gate_min": -9.0,
                "up_l2": 1.0,
                "down_write_l2": 2.5 if leaky else 1.0,
                "exact_zero_fraction": 0.0 if leaky else 1.0,
                "appended_slot_gate_max": 1.5 if leaky else -8.5,
                "appended_slot_down_write_l2": 0.75 if leaky else 0.0,
            }
        resp = {
            "status": "inspected_bf16_forward",
            "compute_dtype": "bfloat16",
            "native_bf16_supported": True,
            "layers": layers,
            "next_token_top_logits": [{"token_id": 42, "logit": 5.0 if not leaky else 8.0}],
            "full_logits_sha256": "f" * 64 if not leaky else "e" * 64,
            "full_logits_linf": 5.0 if not leaky else 8.0,
            "argmax_token_id": 42 if not leaky else 99,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let silent_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(3),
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
    let silent_path = tmp.path().join("silent_cart.json");
    fs::write(&silent_path, silent_cart.to_json_compact().unwrap()).unwrap();
    let leaky_path = tmp.path().join("leaky_cart.json");
    fs::write(&leaky_path, silent_cart.to_json_compact().unwrap()).unwrap();

    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("exec python3 -u {:?}", mock_py.display()))
            .unwrap();
    let pid0 = worker.worker_pid();
    let thresholds = Bf16SilenceGateThresholds::default();

    let too_few = vec![vec![10u32, 11, 12]; 8];
    assert!(
        run_live_worker_bf16_silence_gate(&mut worker, &silent_path, &[], &too_few, &thresholds)
            .is_err()
    );

    let prefixes = default_live_bf16_background_prefixes(16, 151_936);
    assert_eq!(prefixes.len(), 16);

    let ok_rep =
        run_live_worker_bf16_silence_gate(&mut worker, &silent_path, &[], &prefixes, &thresholds)
            .unwrap();
    assert_eq!(ok_rep.worker_pid, pid0);
    assert_eq!(ok_rep.inspect_layers, vec![3]);
    assert!(ok_rep.gate_holds);
    assert_eq!(ok_rep.max_direct_slot_down_write_l2, 0.0);

    let bad_rep =
        run_live_worker_bf16_silence_gate(&mut worker, &leaky_path, &[], &prefixes, &thresholds)
            .unwrap();
    assert_eq!(bad_rep.worker_pid, pid0);
    assert!(!bad_rep.gate_holds);
    assert!(bad_rep.max_direct_slot_down_write_l2 > thresholds.max_direct_slot_down_write_l2);
}
