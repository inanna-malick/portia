#![cfg(target_os = "linux")]

use safetensors_surgeon::{
    apply_checkpoint_patch, CheckpointPatchPlan, ColFill, RawSliceFill, RowFill, TensorEdit,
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
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "rss_child", "--nocapture", "--test-threads=1"])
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
        TensorEdit::ReplaceRows2D { rows_by_index },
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
        high_water_kib <= 64 * 1024,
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
