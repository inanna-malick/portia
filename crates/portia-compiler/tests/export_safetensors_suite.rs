//! Streaming pure-Rust `.safetensors` cartridge exporter tests (`export_safetensors`).

use half::bf16;
use portia_compiler::export_safetensors::{
    export_cartridge_to_safetensors_dir, export_cartridge_to_safetensors_dir_with_options,
    ExportSafetensorsOptions,
};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::LayerIndex;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::Value;
use std::collections::BTreeMap;
use tempfile::TempDir;

#[test]
fn exports_qwen35_nested_text_config_safetensors_in_pure_rust() {
    let tmp = TempDir::new().unwrap();
    let in_dir = tmp.path().join("hf_in");
    let out_dir = tmp.path().join("hf_out");
    std::fs::create_dir_all(&in_dir).unwrap();

    std::fs::write(
        in_dir.join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B-Base","model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"hidden_size":4,"intermediate_size":6}}"#,
    )
    .unwrap();

    let bf_zeros = |n: usize| -> Vec<u8> {
        vec![bf16::from_f32(0.5); n]
            .into_iter()
            .flat_map(|x| x.to_le_bytes())
            .collect()
    };
    let g_buf = bf_zeros(6 * 4);
    let d_buf = bf_zeros(4 * 6);
    let mut tensors = Vec::new();
    for l in 0..2 {
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.gate_proj.weight"),
            vec![6, 4],
            g_buf.clone(),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.up_proj.weight"),
            vec![6, 4],
            g_buf.clone(),
        ));
        tensors.push((
            format!("model.language_model.layers.{l}.mlp.down_proj.weight"),
            vec![4, 6],
            d_buf.clone(),
        ));
    }
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, sh, b)| {
            (
                k.as_str(),
                TensorView::new(Dtype::BF16, sh.clone(), b).unwrap(),
            )
        })
        .collect();
    serialize_to_file(views, None, &in_dir.join("model.safetensors")).unwrap();

    let mut permanent_static = BTreeMap::new();
    permanent_static.insert(
        LayerIndex::new(1),
        vec![WireSlotEntryJson {
            slot_lo: 6,
            slot_hi: 8,
            w_gate: vec![vec![1.0; 4], vec![2.0; 4]],
            w_up: vec![vec![0.5; 4], vec![-0.5; 4]],
            w_down: vec![vec![0.25, -0.25]; 4],
            ..Default::default()
        }],
    );
    let cart = WireCartridgeManifestJson {
        header: None,
        model_id: Some("Qwen/Qwen3.5-0.8B-Base".into()),
        checkpoint_compatibility: None,
        base_intermediate_size: 6,
        widened_slots: 2,
        banks: BTreeMap::new(),
        permanent_static,
        mode_grammars: BTreeMap::new(),
        bisimulation_receipt: None,
        ..Default::default()
    };
    let cart_path = tmp.path().join("cart.json");
    std::fs::write(&cart_path, cart.to_json_compact().unwrap()).unwrap();

    let receipt =
        export_cartridge_to_safetensors_dir(&in_dir, &cart_path, &out_dir, &[], false).unwrap();
    assert_eq!(receipt.tensors_modified, 6);
    let patched_cfg: Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("config.json")).unwrap())
            .unwrap();
    assert_eq!(patched_cfg["text_config"]["intermediate_size"], 8);
    let exported_prov: Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("portia_model_provenance.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(exported_prov["model_family"], "Qwen/Qwen3.5-0.8B-Base");
    assert_eq!(exported_prov["exported_widened_slots"], 2);

    // 1. Base cartridge against Instruct checkpoint must fail closed:
    let instruct_dir = tmp.path().join("hf_instruct");
    std::fs::create_dir_all(&instruct_dir).unwrap();
    std::fs::write(
        instruct_dir.join("config.json"),
        r#"{"_name_or_path":"Qwen/Qwen3.5-0.8B","model_type":"qwen3_5","text_config":{"num_hidden_layers":2,"hidden_size":4,"intermediate_size":6}}"#,
    )
    .unwrap();
    std::fs::copy(
        in_dir.join("model.safetensors"),
        instruct_dir.join("model.safetensors"),
    )
    .unwrap();
    assert!(export_cartridge_to_safetensors_dir(
        &instruct_dir,
        &cart_path,
        &tmp.path().join("bad_out_instruct"),
        &[],
        false,
    )
    .is_err());

    // 2. Non-empty dynamic `banks` without `--include-bank` must fail closed unless `static_only=true`:
    let mut dyn_cart = cart;
    let mut l1_map = BTreeMap::new();
    l1_map.insert(
        LayerIndex::new(0),
        vec![WireSlotEntryJson {
            slot_lo: 6,
            slot_hi: 8,
            w_gate: vec![vec![1.0; 4], vec![2.0; 4]],
            w_up: vec![vec![0.5; 4], vec![-0.5; 4]],
            w_down: vec![vec![0.25, -0.25]; 4],
            ..Default::default()
        }],
    );
    dyn_cart.banks.insert(
        portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk),
        l1_map,
    );
    let dyn_cart_path = tmp.path().join("dyn_cart.json");
    std::fs::write(&dyn_cart_path, dyn_cart.to_json_compact().unwrap()).unwrap();
    let err = export_cartridge_to_safetensors_dir(
        &in_dir,
        &dyn_cart_path,
        &tmp.path().join("bad_out_dyn"),
        &[],
        false,
    )
    .unwrap_err();
    assert!(err.to_string().contains("declares dynamic banks"));

    let ok_static = export_cartridge_to_safetensors_dir_with_options(
        &in_dir,
        &dyn_cart_path,
        &tmp.path().join("ok_out_static_only"),
        &[],
        false,
        &ExportSafetensorsOptions {
            static_only: true,
            ..ExportSafetensorsOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ok_static.tensors_modified, 6);
}
