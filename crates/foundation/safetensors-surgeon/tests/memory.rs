#![cfg(target_os = "linux")]

use safetensors_surgeon::{
    apply_checkpoint_patch, CheckpointPatchPlan, ColFill, OutputStrategy, Qwen35HybridWidenPlan,
    RawSliceFill, RowFill, TensorEdit,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::Path;
use std::process::Command;

const SHARD_BYTES: u64 = 64 * 1024 * 1024;
const INKLING_EMBED_ROWS: usize = 201_024;
const INKLING_HIDDEN: usize = 2_304;
const INKLING_EMBED_BYTES: u64 = (INKLING_EMBED_ROWS * INKLING_HIDDEN * 2) as u64; // ~883.4 MiB BF16
const CHILD_FLAG: &str = "SAFETENSORS_SURGEON_RSS_CHILD";

#[test]
fn rss_is_bounded_in_subprocess() {
    assert_bounded_child("rss_child");
}

fn assert_bounded_child(name: &str) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD_FLAG, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "RSS subprocess failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    print!("{}", String::from_utf8_lossy(&output.stdout));
}

#[test]
fn rss_child() {
    if std::env::var_os(CHILD_FLAG).is_none() {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("input");
    let output = directory.path().join("output");
    fs::create_dir(&input).unwrap();
    create_sparse_checkpoint(&input);
    let one = NonZeroUsize::new(1).unwrap();
    let two = NonZeroUsize::new(2).unwrap();
    let mut plan = CheckpointPatchPlan::default();
    plan.insert_edit(
        "weight0",
        TensorEdit::AppendCols2D {
            fill: ColFill::Zeros { added_cols: one },
        },
    )
    .unwrap();

    let mut rows_by_index = BTreeMap::new();
    for tid in [0usize, 199_998, 200_040, 200_056] {
        rows_by_index.insert(tid, vec![0.5_f32; INKLING_HIDDEN]);
    }
    plan.insert_edit(
        "model.llm.embed.weight",
        TensorEdit::ReplaceRows2D { rows_by_index, append: None },
    )
    .unwrap();
    plan.insert_edit(
        "model.llm.layers.22.mlp.gate.bias",
        TensorEdit::AppendVec1D {
            fill: RowFill::Values {
                added_rows: two,
                data: vec![-1.0, -0.05],
            },
        },
    )
    .unwrap();
    plan.insert_edit(
        "model.llm.layers.22.mlp.experts.w13_weight",
        TensorEdit::AppendExperts3D {
            fill: RawSliceFill::Zeros { added_experts: two },
        },
    )
    .unwrap();

    let expert_base_bytes = 128_u64 * 64 * 64;
    let expert_added_bytes = 2_u64 * 64 * 64;
    let bias_base_bytes = 128_u64 * 4;
    let bias_added_bytes = 2_u64 * 4;
    let expected_in = 4 * SHARD_BYTES + INKLING_EMBED_BYTES + expert_base_bytes + bias_base_bytes;
    let expected_delta = (4 + expert_added_bytes + bias_added_bytes) as i64;

    let receipt = apply_checkpoint_patch(&input, &output, &plan).unwrap();
    assert_eq!(receipt.total_input_tensor_bytes, expected_in);
    assert_eq!(
        receipt.total_tensor_bytes,
        expected_in + expected_delta as u64
    );
    assert_eq!(receipt.tensor_byte_delta, expected_delta);
    assert_eq!(receipt.shards.len(), 6);
    assert_eq!(receipt.tensors_modified, 4);
    let mut file = File::open(output.join("model-00001-of-00006.safetensors")).unwrap();
    let mut prefix = [0_u8; 8];
    file.read_exact(&mut prefix).unwrap();
    let mut header = vec![0; u64::from_le_bytes(prefix) as usize];
    file.read_exact(&mut header).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&header).unwrap();
    assert_eq!(header["weight0"]["shape"], json!([1, SHARD_BYTES / 4 + 1]));

    assert_peak_rss();
}

fn assert_peak_rss() {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let high_water_kib = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse::<u64>()
        .unwrap();
    println!("peak RSS: {high_water_kib} KiB (limit: 65536 KiB)");
    assert!(
        high_water_kib < 64 * 1024,
        "peak RSS was {high_water_kib} KiB; limit is 65536 KiB"
    );
}

fn write_sparse_shard(
    input: &Path,
    filename: &str,
    tensors: serde_json::Map<String, serde_json::Value>,
    payload_bytes: u64,
) {
    let mut header = serde_json::to_vec(&tensors).unwrap();
    header.resize(header.len().div_ceil(8) * 8, b' ');
    let mut file = File::create(input.join(filename)).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(&header).unwrap();
    file.set_len(8 + header.len() as u64 + payload_bytes)
        .unwrap();
}

fn create_sparse_checkpoint(input: &Path) {
    let mut weight_map = serde_json::Map::new();
    for shard in 0..4 {
        let name = format!("weight{shard}");
        let filename = format!("model-{:05}-of-00006.safetensors", shard + 1);
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            name.clone(),
            json!({
                "dtype": "F32",
                "shape": [1, SHARD_BYTES / 4],
                "data_offsets": [0, SHARD_BYTES]
            }),
        );
        write_sparse_shard(input, &filename, tensors, SHARD_BYTES);
        weight_map.insert(name, json!(filename));
    }

    // Shard 5: Full-scale Inkling-2-Mini BF16 [201024, 2304] embedding table (~926 MiB).
    let embed_shard = "model-00005-of-00006.safetensors";
    let mut embed_tensors = serde_json::Map::new();
    embed_tensors.insert(
        "model.llm.embed.weight".into(),
        json!({
            "dtype": "BF16",
            "shape": [INKLING_EMBED_ROWS, INKLING_HIDDEN],
            "data_offsets": [0, INKLING_EMBED_BYTES]
        }),
    );
    write_sparse_shard(input, embed_shard, embed_tensors, INKLING_EMBED_BYTES);
    weight_map.insert("model.llm.embed.weight".into(), json!(embed_shard));

    // Shard 6: 1D router bias + 3D F8_E4M3 expert tensor.
    let moe_shard = "model-00006-of-00006.safetensors";
    let bias_bytes = 128_u64 * 4;
    let exp_bytes = 128_u64 * 64 * 64;
    let mut moe_tensors = serde_json::Map::new();
    moe_tensors.insert(
        "model.llm.layers.22.mlp.gate.bias".into(),
        json!({
            "dtype": "F32",
            "shape": [128],
            "data_offsets": [0, bias_bytes]
        }),
    );
    moe_tensors.insert(
        "model.llm.layers.22.mlp.experts.w13_weight".into(),
        json!({
            "dtype": "F8_E4M3",
            "shape": [128, 64, 64],
            "data_offsets": [bias_bytes, bias_bytes + exp_bytes]
        }),
    );
    write_sparse_shard(input, moe_shard, moe_tensors, bias_bytes + exp_bytes);
    weight_map.insert("model.llm.layers.22.mlp.gate.bias".into(), json!(moe_shard));
    weight_map.insert(
        "model.llm.layers.22.mlp.experts.w13_weight".into(),
        json!(moe_shard),
    );

    let total_bytes = 4 * SHARD_BYTES + INKLING_EMBED_BYTES + bias_bytes + exp_bytes;
    serde_json::to_writer(
        File::create(input.join("model.safetensors.index.json")).unwrap(),
        &json!({ "metadata": { "total_size": total_bytes }, "weight_map": weight_map }),
    )
    .unwrap();
}

#[test]
fn qwen35_rss_is_bounded_in_subprocess() {
    assert_bounded_child("qwen35_rss_child");
}

#[test]
fn qwen35_rss_child() {
    if std::env::var_os(CHILD_FLAG).is_none() {
        return;
    }
    for (dtype, size) in [("BF16", 2), ("F16", 2), ("F32", 4)] {
        for sharded in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let input = temp.path().join("base");
            fs::create_dir(&input).unwrap();
            let prefix = if sharded {
                "model.language_model.layers"
            } else {
                "model.layers"
            };
            let mut config = json!({
                "model_type": "qwen3_5_text",
                "num_hidden_layers": 2, "hidden_size":512, "intermediate_size":128,
                "num_attention_heads": 4, "num_key_value_heads":2, "head_dim":16,
                "linear_num_key_heads": 2, "linear_num_value_heads":4,
                "linear_key_head_dim":32, "linear_value_head_dim":32,
                "layer_types":["linear_attention","full_attention"],
            });
            if sharded {
                config = json!({"text_config": config});
            }
            fs::write(
                input.join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
            let mut shapes = Vec::new();
            for i in 0..2 {
                for (proj, dims) in [
                    ("gate_proj", [128, 512]),
                    ("up_proj", [128, 512]),
                    ("down_proj", [512, 128]),
                ] {
                    shapes.push((format!("{prefix}.{i}.mlp.{proj}.weight"), dims.to_vec()));
                }
            }
            for (proj, dims) in [
                ("in_proj_qkv.weight", vec![256, 512]),
                ("conv1d.weight", vec![256, 1, 4]),
                ("A_log", vec![4]),
                ("dt_bias", vec![4]),
                ("in_proj_a.weight", vec![4, 512]),
                ("in_proj_b.weight", vec![4, 512]),
                ("in_proj_z.weight", vec![128, 512]),
                ("out_proj.weight", vec![512, 128]),
                ("norm.weight", vec![32]),
            ] {
                shapes.push((format!("{prefix}.0.linear_attn.{proj}"), dims));
            }
            for (proj, dims) in [
                ("q_proj", [128, 512]),
                ("k_proj", [32, 512]),
                ("v_proj", [32, 512]),
                ("o_proj", [512, 64]),
            ] {
                shapes.push((format!("{prefix}.1.self_attn.{proj}.weight"), dims.to_vec()));
            }
            let mut weight_map = BTreeMap::new();
            let shards = if sharded { 2 } else { 1 };
            for s in 0..shards {
                let filename = if sharded {
                    format!("part-{s}.safetensors")
                } else {
                    "model.safetensors".into()
                };
                let mut tensors = serde_json::Map::new();
                let mut offset = 0;
                for (name, shape) in shapes.iter().skip(s).step_by(shards) {
                    let end = offset + shape.iter().product::<usize>() * size;
                    tensors.insert(
                        name.clone(),
                        json!({"dtype": dtype,"shape":shape,"data_offsets":[offset,end]}),
                    );
                    weight_map.insert(name, filename.clone());
                    offset = end;
                }
                write_sparse_shard(&input, &filename, tensors, offset as u64);
            }
            if sharded {
                fs::write(
                    input.join("model.safetensors.index.json"),
                    serde_json::to_vec(&json!({"metadata":{},"weight_map":weight_map})).unwrap(),
                )
                .unwrap();
            }
            // New Q/K/V projection alone is 64 MiB (128 MiB in F32), exclusive of
            // all other matrices. Materializing it would exceed the process gate.
            let plan = Qwen35HybridWidenPlan::zero_widen_identity(
                512,
                1,
                16,
                OutputStrategy::CopyUnmodifiedShards,
            )
            .into_patch_plan(&input)
            .unwrap();
            let r = apply_checkpoint_patch(&input, &temp.path().join("wide"), &plan).unwrap();
            assert!(r.tensor_byte_delta > 64 * 1024 * 1024);
            print!("Qwen3.5 {dtype} sharded={sharded}: ");
            assert_peak_rss();
        }
    }
}
