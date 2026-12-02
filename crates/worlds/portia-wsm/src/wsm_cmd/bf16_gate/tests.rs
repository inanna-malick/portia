use super::*;
use half::bf16;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir_with_receipt, export_zero_widen_checkpoint,
    ExportSafetensorsOptions,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::provenance::{
    ComputeDtype, MeasuredWorkerHello, QueryLayout, RmsNormWeightConvention,
};
use portia_core::LayerIndex;
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::{BTreeMap, BTreeSet};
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

fn tokenizer_fixture(width: u32, role_start: Option<u32>) -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for id in 0..width {
        let content = if Some(id) == role_start {
            "<|im_start|>".to_owned()
        } else if id == 0 {
            "<|endoftext|>".to_owned()
        } else {
            format!("t{id}")
        };
        if id == 0 || Some(id) == role_start {
            added.push(serde_json::json!({"id":id, "content":content, "special":true,
                "normalized":false, "lstrip":false, "rstrip":false, "single_word":false}));
        }
        vocab.insert(content, id.into());
    }
    serde_json::to_vec(&serde_json::json!({"version":"1.0", "added_tokens":added,
        "model":{"type":"BPE","vocab":vocab,"merges":[]}})).unwrap()
}

fn profile_fixture(width: u32, role_start: Option<u32>) -> ResolvedStopProfile {
    ResolvedStopProfile::from_checkpoint(
        None, Some(&tokenizer_fixture(width, role_start)), None,
        portia_arch::model_identity::RoleBoundaryRequirement::StopTokensOnly,
    ).unwrap()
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
    fs::write(dir.join("tokenizer.json"), tokenizer_fixture(vocab as u32, None)).unwrap();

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

/// Write Astra `B5`'s exact 2D uniform-embedding tied Qwen3 host where stock logits tie at token `0`.
fn write_uniform_2d_tied_qwen3_checkpoint(dir: &Path, norm_val: f64, last_row: f64) {
    fs::create_dir_all(dir).unwrap();
    let d = 2usize;
    let m = 2usize;
    let vocab = 4usize;
    let n_q = 1usize;
    let n_kv = 1usize;
    let hd = 2usize;

    let cfg = serde_json::json!({
        "model_type": "qwen3",
        "hidden_size": d,
        "intermediate_size": m,
        "num_hidden_layers": 1,
        "vocab_size": vocab,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true
    });
    fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    fs::write(dir.join("tokenizer.json"), tokenizer_fixture(vocab as u32, None)).unwrap();

    let mut embed = vec![1.0; vocab * d];
    embed[(vocab - 1) * d..].fill(last_row);
    let raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight".into(),
            vec![vocab, d],
            bf16_bytes(&embed),
        ),
        (
            "model.norm.weight".into(),
            vec![d],
            bf16_bytes(&vec![norm_val; d]),
        ),
        (
            "model.layers.0.input_layernorm.weight".into(),
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".into(),
            vec![d],
            bf16_bytes(&vec![1.0; d]),
        ),
        (
            "model.layers.0.self_attn.q_norm.weight".into(),
            vec![hd],
            bf16_bytes(&vec![1.0; hd]),
        ),
        (
            "model.layers.0.self_attn.k_norm.weight".into(),
            vec![hd],
            bf16_bytes(&vec![1.0; hd]),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            vec![n_q * hd, d],
            bf16_bytes(&vec![0.0; n_q * hd * d]),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            vec![n_kv * hd, d],
            bf16_bytes(&vec![0.0; n_kv * hd * d]),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".into(),
            vec![n_kv * hd, d],
            bf16_bytes(&vec![0.0; n_kv * hd * d]),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            vec![d, n_q * hd],
            bf16_bytes(&vec![0.0; d * n_q * hd]),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".into(),
            vec![m, d],
            bf16_bytes(&vec![0.0; m * d]),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            vec![m, d],
            bf16_bytes(&vec![0.0; m * d]),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            vec![d, m],
            bf16_bytes(&vec![0.0; d * m]),
        ),
    ];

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
fn background_role_probes_follow_the_checkpoint_across_vocabularies() {
    for (width, start) in [
        (248_320, Some(248_045)),
        (200_064, Some(200_019)),
        (131_072, None),
    ] {
        let profile = profile_fixture(width, start);
        let dynamic = default_live_bf16_background_prefixes(16, &profile).unwrap();
        let physical = static_silent_background_prefixes(&profile).unwrap();
        assert!(dynamic.iter().flatten().all(|&id| Some(id) == start || (id > 0 && id < width)));
        if width > 200_000 {
            assert!(dynamic.iter().flatten().any(|&id| Some(id) != start && id > 190_000));
        }
        if let Some(id) = start {
            assert_eq!((dynamic[0][0], dynamic[1][4], physical[0][0]), (id, id, id));
        }
        assert!(!dynamic
            .iter()
            .chain(&physical)
            .flatten()
            .any(|&id| id == 151_644));
    }
}

#[test]
fn mixed_gate_reopens_installed_triplet_and_preserves_only_widened_rows_in_overlay() {
    use super::manifest_and_sidecar::{parse_gate_manifest, MixedGateMount};
    use portia_compiler::load_exact_safetensor_f64;
    use portia_compiler::wire::WireNativeMlpReplaceSpecJson;

    let tmp = tempfile::tempdir().unwrap();
    let stock = tmp.path().join("stock");
    write_tiny_qwen3_checkpoint(&stock);
    let switched = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 17,
        w_gate: vec![vec![0.25; 8]],
        w_up: vec![vec![0.5; 8]],
        w_down: vec![vec![1.0]; 8],
        ..Default::default()
    };
    let source = WireCartridgeManifestJson {
        model_id: Some("custom/qwen3".into()),
        base_intermediate_size: 16,
        widened_slots: 1,
        native_slot_replacements: vec![WireNativeMlpReplaceSpecJson {
            layer_index: 1,
            slot_indices: vec![5],
            gate_rows: vec![2.0; 8],
            up_rows: vec![-4.0; 8],
            down_cols: vec![8.0; 8],
            expected_base_triplet_sha256: String::new(),
        }],
        banks: BTreeMap::from([(
            portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk),
            BTreeMap::from([(LayerIndex::new(0), vec![switched])]),
        )]),
        ..Default::default()
    };
    let path = tmp.path().join("source.json");
    fs::write(&path, source.to_json_compact().unwrap()).unwrap();
    let parsed = parse_gate_manifest(&path).unwrap();
    let prepared =
        MixedGateMount::prepare(&parsed, &path, &stock, tmp.path(), Some("custom/qwen3")).unwrap();
    let overlay = parse_gate_manifest(&prepared.overlay).unwrap();
    assert_eq!(overlay.manifest.banks, source.banks);
    assert!(overlay.manifest.native_slot_replacements.is_empty());
    for (name, expected) in [("gate_proj", 2.0), ("up_proj", -4.0), ("down_proj", 8.0)] {
        let tensor = format!("model.layers.1.mlp.{name}.weight");
        let (base_shape, base) = load_exact_safetensor_f64(&stock, &tensor).unwrap();
        let (shape, actual) = load_exact_safetensor_f64(&prepared.checkpoint, &tensor).unwrap();
        assert_eq!(shape, base_shape);
        let mut wanted = base;
        for column in 0..8 {
            let offset = if name == "down_proj" {
                column * 16 + 5
            } else {
                5 * 8 + column
            };
            assert_ne!(wanted[offset], expected);
            wanted[offset] = expected;
        }
        assert_eq!(actual, wanted);
    }
    let wrapped = tmp.path().join("wrapped.json");
    fs::write(&wrapped, serde_json::to_vec(&serde_json::json!({
        "manifest": source, "native_slot_replacements": []
    })).unwrap()).unwrap();
    let conflicting = parse_gate_manifest(&wrapped).unwrap();
    let error = MixedGateMount::prepare(&conflicting, &wrapped, &stock, tmp.path(), Some("custom/qwen3"))
        .err().expect("mismatched inner and outer declarations were accepted");
    assert!(error.to_string().contains("conflicting inner/outer native_slot_replacements"));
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
fn bf16_physical_gate_ignores_only_rows_outside_effective_tokenizer() {
    let tmp = tempfile::tempdir().unwrap();
    let stock = tmp.path().join("stock");
    let arm = tmp.path().join("arm");
    write_uniform_2d_tied_qwen3_checkpoint(&stock, 1.0, 1.0);
    write_uniform_2d_tied_qwen3_checkpoint(&arm, 1.0, 100.0);

    let visible_leak = run_bf16_physical_gate(&stock, &stock, &arm, None).unwrap();
    assert!(!visible_leak.gate_holds);
    for dir in [&stock, &arm] {
        fs::write(dir.join("tokenizer.json"), tokenizer_fixture(3, None)).unwrap();
    }
    let padded = run_bf16_physical_gate(&stock, &stock, &arm, None).unwrap();
    assert!(padded.gate_holds);
    assert!(padded.active_vs_zero_widen.bit_identical_all_positions);

    fs::write(arm.join("tokenizer.json"), tokenizer_fixture(3, Some(2))).unwrap();
    assert!(run_bf16_physical_gate(&stock, &stock, &arm, None).is_err());
}

#[test]
fn bf16_physical_gate_fails_closed_on_bf16_max_overflow_times_zero_nan_witness() {
    let tmp = tempfile::tempdir().unwrap();
    let stock = tmp.path().join("stock_2d");
    write_uniform_2d_tied_qwen3_checkpoint(&stock, 1.0, 1.0);

    let zw = tmp.path().join("zw_2d");
    export_zero_widen_checkpoint(&stock, &zw, NonZeroUsize::new(1).unwrap(), true).unwrap();

    // `[control]` Finite zero slot passes cleanly even when stock logits tie at token 0.
    let zero_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 2,
        widened_slots: 1,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 2,
                slot_hi: 3,
                w_gate: vec![vec![0.0, 0.0]],
                w_up: vec![vec![0.0, 0.0]],
                w_down: vec![vec![0.0], vec![0.0]],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let zero_json = tmp.path().join("zero_2d.json");
    fs::write(&zero_json, zero_cart.to_json_compact().unwrap()).unwrap();
    let active_zero_dir = tmp.path().join("active_zero_2d");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock,
        &zero_json,
        &active_zero_dir,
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
    let ok_rep = run_bf16_physical_gate(&stock, &zw, &active_zero_dir, None).unwrap();
    assert!(ok_rep.gate_holds);

    // `[witness B5]` Appending finite `bf16::MAX` (`[M, M]`) gate weights with `0.0` up/down
    // overflows `round_bf16([M, M] . [1, 1])` to `+Inf`, then `Inf * 0.0 = NaN`; MUST fail closed!
    let m_max = bf16::MAX.to_f32();
    let nan_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 2,
        widened_slots: 1,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 2,
                slot_hi: 3,
                w_gate: vec![vec![m_max, m_max]],
                w_up: vec![vec![0.0, 0.0]],
                w_down: vec![vec![0.0], vec![0.0]],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let nan_json = tmp.path().join("nan_2d.json");
    fs::write(&nan_json, nan_cart.to_json_compact().unwrap()).unwrap();
    let active_nan_dir = tmp.path().join("active_nan_2d");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock,
        &nan_json,
        &active_nan_dir,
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

    let err = run_bf16_physical_gate(&stock, &zw, &active_nan_dir, None)
        .expect_err("bf16::MAX [M, M] * 0.0 NaN intermediate MUST fail closed");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("non-finite"),
        "expected non-finite failure diagnostic, got: {msg}"
    );

    // `[witness B5-norm]` Non-finite final norm weight also fails closed before logit comparison.
    let bad_norm_arm = tmp.path().join("bad_norm_2d");
    write_uniform_2d_tied_qwen3_checkpoint(&bad_norm_arm, f64::NAN, 1.0);
    assert!(
        run_bf16_physical_gate(&stock, &zw, &bad_norm_arm, None).is_err(),
        "NaN final_norm weight must fail closed"
    );
}

#[test]
fn live_worker_bf16_silence_gate_isolates_direct_leakage_on_single_pid() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_worker.py");
    fs::write(
        &mock_py,
        r#"import json, os, pathlib, struct, sys

VOCAB_COLS = 128

def bf16_le(v):
    return struct.pack("<f", float(v))[2:4]

mounted = None
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        mounted = cp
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
        leaky = mounted and "leaky" in str(mounted)
        rec = req.get("record_sidecar_out")
        res = req.get("restore_sidecar_path")
        winner = 99 if leaky else 42
        peak = 8.0 if leaky else 5.0
        if rec:
            seq_len = max(1, len(req.get("token_ids", [1])))
            row = bytearray()
            for col in range(VOCAB_COLS):
                row.extend(bf16_le(peak if col == winner else 0.25))
            val_bf16 = bytes(row) * seq_len
            hdr = json.dumps({"logits": {"dtype": "BF16", "shape": [seq_len, VOCAB_COLS], "data_offsets": [0, len(val_bf16)]}}).encode("utf-8")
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
            "next_token_top_logits": [{"token_id": winner, "logit": peak}],
            "full_logits_sha256": "f" * 64 if not leaky else "e" * 64,
            "full_logits_linf": peak,
            "argmax_token_id": winner,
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
        run_live_worker_bf16_silence_gate(
            &mut worker,
            &silent_path,
            &[],
            Bf16BackgroundPrefixes::Explicit(&too_few),
            &thresholds,
            Bf16GateOptions::default(),
        )
            .is_err()
    );

    let prefixes = default_live_bf16_background_prefixes(16, &profile_fixture(64, Some(40))).unwrap();
    assert_eq!(prefixes.len(), 16);

    let ok_rep =
        run_live_worker_bf16_silence_gate(
            &mut worker,
            &silent_path,
            &[],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
            .unwrap();
    assert_eq!(ok_rep.worker_pid, pid0);
    assert_eq!(ok_rep.inspect_layers, vec![3]);
    assert!(ok_rep.gate_holds);
    assert!(ok_rep.production_bf16_qualified);
    assert_eq!(ok_rep.max_direct_slot_down_write_l2, 0.0);

    let bad_rep =
        run_live_worker_bf16_silence_gate(
            &mut worker,
            &leaky_path,
            &[],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
            .unwrap();
    assert_eq!(bad_rep.worker_pid, pid0);
    assert!(!bad_rep.gate_holds);
    assert!(!bad_rep.production_bf16_qualified);
    assert!(bad_rep.max_direct_slot_down_write_l2 > thresholds.max_direct_slot_down_write_l2);
}

#[test]
fn live_worker_bf16_gate_separates_production_bf16_qualified_from_diagnostic_tiers_and_checks_b7() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_b6_b7.py");
    fs::write(
        &mock_py,
        r#"import json, os, pathlib, struct, sys

MODE = os.environ.get("MOCK_MODE", "native_bf16")

def bf16_le(v):
    return struct.pack("<f", float(v))[2:4]

for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        is_mounted = bool(cp) and str(cp).lower() != "none"
        if is_mounted and MODE == "unmounted_active":
            is_mounted = False
        sha = req.get("expected_sha256") if is_mounted else None
        if is_mounted and MODE == "wrong_reload_sha":
            sha = "0" * 64
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": is_mounted,
            "cartridge_sha256": sha,
            "mounted_banks_sha256": sha,
            "available_banks": [],
            "has_permanent_static": is_mounted,
        }
    elif op == "inspect_bf16_forward":
        tids = req.get("token_ids", [1, 2, 3, 4])
        rec = req.get("record_sidecar_out")
        seq_len = len(tids) if MODE != "bad_row_count" else (len(tids) + 1)
        cols = 1 if MODE == "one_col_argmax42" else 64
        true_winner = 11 if cols > 11 else 0
        reported_winner = 42 if MODE in ("one_col_argmax42", "wrong_argmax") else true_winner
        if rec:
            row = bytearray()
            for col in range(cols):
                row.extend(bf16_le(3.5 if col == true_winner else -1.0))
            val_bf16 = bytes(row) * seq_len
            hdr = json.dumps({"logits": {"dtype": "BF16", "shape": [seq_len, cols], "data_offsets": [0, len(val_bf16)]}}).encode("utf-8")
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            pathlib.Path(rec).write_bytes(struct.pack("<Q", len(hdr)) + hdr + val_bf16)
        layers = {
            str(lid): {
                "gate_max": -9.0,
                "gate_min": -10.0,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
            for lid in req.get("inspect_layers", [0])
        }
        if MODE == "fp16":
            cdtype, nat = "float16", False
        elif MODE == "emulated_bf16":
            cdtype, nat = "bfloat16", False
        elif MODE == "unverified_bf16":
            cdtype, nat = "bfloat16", None
        elif MODE == "missing_dtype":
            cdtype, nat = None, None
        else:
            cdtype, nat = "bfloat16", True
        resp = {
            "status": "inspected_bf16_forward",
            "compute_dtype": cdtype,
            "native_bf16_supported": nat,
            "layers": layers,
            "next_token_top_logits": [{"token_id": reported_winner, "logit": 3.5}],
            "full_logits_sha256": "a" * 64,
            "full_logits_linf": 3.5,
            "argmax_token_id": reported_winner,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let cart = WireCartridgeManifestJson {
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
    let cart_path = tmp.path().join("cart.json");
    fs::write(&cart_path, cart.to_json_compact().unwrap()).unwrap();

    let prefixes = default_live_bf16_background_prefixes(16, &profile_fixture(64, None)).unwrap();
    let thresholds = Bf16SilenceGateThresholds::default();
    let spawn = |mode: &str| {
        StdioQwenWorkerClient::spawn_shell(&format!(
            "MOCK_MODE={mode} exec python3 -u {:?}",
            mock_py.display()
        ))
        .unwrap()
    };

    // `[B6]` Only native `bfloat16` sets `production_bf16_qualified == true`; `--allow-fp16-dev`
    // permits `gate_holds == true` on diagnostic tiers while keeping `production_bf16_qualified == false`.
    let mut w_nat = spawn("native_bf16");
    let rep_nat = run_live_worker_bf16_silence_gate(
        &mut w_nat,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
    )
    .unwrap();
    assert!(rep_nat.gate_holds && rep_nat.production_bf16_qualified);
    assert_eq!(rep_nat.qualification_tier, "qualified_bf16");

    for (mode, expected_dev_tier) in [
        ("fp16", "diagnostic_fp16"),
        ("emulated_bf16", "diagnostic_emulated_bf16"),
        ("unverified_bf16", "diagnostic_unverified_bf16"),
    ] {
        let mut w_strict = spawn(mode);
        let rep_strict = run_live_worker_bf16_silence_gate(
            &mut w_strict,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
        .unwrap();
        assert!(!rep_strict.gate_holds && !rep_strict.production_bf16_qualified);

        let mut w_dev = spawn(mode);
        let rep_dev = run_live_worker_bf16_silence_gate(
            &mut w_dev,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
        )
        .unwrap();
        assert!(
            rep_dev.gate_holds && !rep_dev.production_bf16_qualified,
            "{mode} with allow_fp16_dev must set gate_holds=true and production_bf16_qualified=false"
        );
        assert_eq!(rep_dev.qualification_tier, expected_dev_tier);
    }

    let mut w_miss = spawn("missing_dtype");
    let rep_miss = run_live_worker_bf16_silence_gate(
        &mut w_miss,
        &cart_path,
        &[0],
        Bf16BackgroundPrefixes::Explicit(&prefixes),
        &thresholds,
        Bf16GateOptions { allow_fp16_dev: true, ..Default::default() },
    )
    .unwrap();
    assert!(!rep_miss.gate_holds && !rep_miss.production_bf16_qualified);

    // `[B7]` Reject unmounted active reload, wrong reload SHA, bad row count, `[seq_len, 1]` + argmax 42,
    // wrong argmax vs peak, and a mismatched effective vocabulary.
    for bad_mode in [
        "unmounted_active",
        "wrong_reload_sha",
        "bad_row_count",
        "one_col_argmax42",
        "wrong_argmax",
    ] {
        let mut w_bad = spawn(bad_mode);
        assert!(
            run_live_worker_bf16_silence_gate(
                &mut w_bad,
                &cart_path,
                &[0],
                Bf16BackgroundPrefixes::Explicit(&prefixes),
                &thresholds,
                Bf16GateOptions::default(),
            )
            .is_err(),
            "B7 violation mode `{bad_mode}` MUST fail closed"
        );
    }

    let tokenizer_dir = tmp.path().join("tokenizer_fixture");
    fs::create_dir(&tokenizer_dir).unwrap();
    fs::write(tokenizer_dir.join("config.json"), br#"{"vocab_size":128}"#).unwrap();
    // Both checkpoints have 128 physical rows. Only the first tokenizer can authorize
    // the actual 64-column sidecar.
    let inside_both = default_live_bf16_background_prefixes(16, &profile_fixture(63, None)).unwrap();
    for width in [64, 63] {
        fs::write(tokenizer_dir.join("tokenizer.json"), tokenizer_fixture(width, None)).unwrap();
        let (config_sha256, tokenizer_sha256) =
            portia_arch::model_identity::compute_raw_config_and_tokenizer_digests(&tokenizer_dir).unwrap();
        let mut worker = spawn("native_bf16");
        worker.provenance.resolved_model_path = Some(tokenizer_dir.display().to_string());
        worker.provenance.measured_hello = Some(MeasuredWorkerHello {
            canonical_model_family: "Qwen/Qwen3-0.6B-Base".into(),
            config_sha256,
            tokenizer_sha256,
            compute_dtype: ComputeDtype::Bfloat16,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            rms_norm_eps: 1e-6,
            query_layout: QueryLayout::Plain,
            tie_word_embeddings: true,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            vocab_size: 128,
            resident_pin_sha256: None,
            recurrent_shutter_sha256: None,
            mounted_banks_sha256: None,
            eos_token_ids: vec![0],
            capabilities: BTreeSet::new(),
        });
        let result = run_live_worker_bf16_silence_gate(
            &mut worker,
            &cart_path,
            &[0],
            Bf16BackgroundPrefixes::Explicit(&inside_both),
            &thresholds,
            Bf16GateOptions::default(),
        );
        if width == 64 {
            assert!(result.unwrap().gate_holds);
        } else {
            assert!(format!("{:#}", result.unwrap_err()).contains("effective tokenizer size (63)"));
        }
    }
}

#[test]
fn b1_b3_b4_distinguish_bit_identity_from_tolerance_and_pos0_exact_vs_1e5() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. Physical gate: exact zero vs small sub-tolerance perturbation (`0 < diff <= 0.05` & `0 < pos0 <= 1e-5`).
    let stock = tmp.path().join("stock");
    write_tiny_qwen3_checkpoint(&stock);
    let zw = tmp.path().join("zw");
    export_zero_widen_checkpoint(&stock, &zw, NonZeroUsize::new(1).unwrap(), true).unwrap();

    // Micro-perturbation: tiny `w_down` (`2^-16`) produces `0 < pos0_diff <= 1e-5` on BF16 sub-ULP/ULP boundary
    // or use `2^-8` (`~0.00390625 <= 0.05`) to test `tolerance_gate_holds == true` vs `bit_identical_all_positions == false`.
    let micro_cart = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B-Base".into()),
        base_intermediate_size: 16,
        widened_slots: 1,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(1),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 17,
                w_gate: vec![vec![1.0; 8]],
                w_up: vec![vec![1.0; 8]],
                w_down: vec![vec![1.0 / 256.0]; 8],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let micro_json = tmp.path().join("micro.json");
    fs::write(&micro_json, micro_cart.to_json_compact().unwrap()).unwrap();
    let micro_dir = tmp.path().join("active_micro");
    export_cartridge_to_safetensors_dir_with_receipt(
        &stock,
        &micro_json,
        &micro_dir,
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
    let phys_rep = run_bf16_physical_gate(&stock, &zw, &micro_dir, None).unwrap();
    assert!(phys_rep.zero_widen_vs_stock.bit_identical_all_positions);
    assert!(phys_rep.zero_widen_vs_stock.tolerance_gate_holds);
    assert_eq!(phys_rep.zero_widen_vs_stock.pos0_exact_zero_fraction, 1.0);
    assert_eq!(phys_rep.zero_widen_vs_stock.pos0_tol_1e5_fraction, 1.0);
    if phys_rep.active_vs_zero_widen.max_abs_logit_diff_vs_control > 0.0 {
        assert!(!phys_rep.active_vs_zero_widen.bit_identical_all_positions);
        assert!(!phys_rep.bit_identical_all_positions);
    }

    // 2. Live worker gate (`B4` witness): moving a non-winning BF16 logit from `1.0` to `1.0078125`
    // (`diff = 0.0078125 <= 0.05`) keeps `tolerance_gate_holds == true` (`gate_holds == true`)
    // while setting `bit_identical_all_positions == false` and `exercised_deployed_export == false` on shell worker.
    let mock_py = tmp.path().join("mock_b4.py");
    fs::write(
        &mock_py,
        r#"import json, os, pathlib, struct, sys

SUBTLE = os.environ.get("SUBTLE_DIFF", "0") == "1"
VOCAB_COLS = 64

def bf16_le(v):
    return struct.pack("<f", float(v))[2:4]

mounted = False
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        mounted = bool(cp) and str(cp).lower() != "none"
        sha = req.get("expected_sha256") if mounted else None
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": mounted,
            "cartridge_sha256": sha,
            "mounted_banks_sha256": sha,
            "available_banks": [],
            "has_permanent_static": mounted,
        }
    elif op == "inspect_bf16_forward":
        tids = req.get("token_ids", [1, 2, 3, 4])
        rec = req.get("record_sidecar_out")
        non_win = 1.0078125 if (mounted and SUBTLE) else 1.0
        if rec:
            row = bytearray()
            for col in range(VOCAB_COLS):
                row.extend(bf16_le(5.0 if col == 7 else non_win))
            val_bf16 = bytes(row) * len(tids)
            hdr = json.dumps({"logits": {"dtype": "BF16", "shape": [len(tids), VOCAB_COLS], "data_offsets": [0, len(val_bf16)]}}).encode("utf-8")
            hdr += b" " * ((8 - len(hdr) % 8) % 8)
            pathlib.Path(rec).write_bytes(struct.pack("<Q", len(hdr)) + hdr + val_bf16)
        layers = {
            str(lid): {
                "gate_max": -9.0,
                "gate_min": -10.0,
                "up_l2": 1.0,
                "down_write_l2": 1.0,
                "exact_zero_fraction": 1.0,
                "appended_slot_gate_max": -9.0,
                "appended_slot_down_write_l2": 0.0,
            }
            for lid in req.get("inspect_layers", [0])
        }
        resp = {
            "status": "inspected_bf16_forward",
            "compute_dtype": "bfloat16",
            "native_bf16_supported": True,
            "layers": layers,
            "next_token_top_logits": [{"token_id": 7, "logit": 5.0}],
            "full_logits_sha256": ("b" * 64) if (mounted and SUBTLE) else ("a" * 64),
            "full_logits_linf": 5.0,
            "argmax_token_id": 7,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let prefixes = default_live_bf16_background_prefixes(16, &profile_fixture(64, None)).unwrap();
    let thresholds = Bf16SilenceGateThresholds::default();

    let mut w_exact = StdioQwenWorkerClient::spawn_shell(&format!(
        "SUBTLE_DIFF=0 exec python3 -u {:?}",
        mock_py.display()
    ))
    .unwrap();
    let rep_exact =
        run_live_worker_bf16_silence_gate(
            &mut w_exact,
            &micro_json,
            &[1],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
            .unwrap();
    assert!(rep_exact.tolerance_gate_holds);
    assert!(rep_exact.bit_identical_all_positions);
    assert!(!rep_exact.exercised_deployed_export);
    assert!(rep_exact.gate_holds);

    let mut w_subtle = StdioQwenWorkerClient::spawn_shell(&format!(
        "SUBTLE_DIFF=1 exec python3 -u {:?}",
        mock_py.display()
    ))
    .unwrap();
    let rep_subtle =
        run_live_worker_bf16_silence_gate(
            &mut w_subtle,
            &micro_json,
            &[1],
            Bf16BackgroundPrefixes::Explicit(&prefixes),
            &thresholds,
            Bf16GateOptions::default(),
        )
            .unwrap();
    assert!(rep_subtle.tolerance_gate_holds);
    assert!(rep_subtle.gate_holds);
    assert!(
        !rep_subtle.bit_identical_all_positions,
        "1.0 -> 1.0078125 BF16 shift inside 0.05 tolerance MUST set bit_identical_all_positions=false"
    );
    assert_eq!(rep_subtle.exact_logits_sha256_match_fraction, 0.0);
}
