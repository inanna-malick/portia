use safetensors_surgeon::{apply_checkpoint_patch, OutputStrategy, Qwen35HybridWidenPlan};
use std::{path::Path, process::Command};

fn python(action: &str, path: &Path) {
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let status = Command::new(python)
        .arg("-I")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/hf_qwen35.py"))
        .arg(action)
        .arg(path)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .status()
        .unwrap();
    assert!(status.success(), "Hugging Face {action} failed");
}

#[test]
fn zero_widen_reloads_with_identical_logits_and_kv_decode() {
    let dir = tempfile::tempdir().unwrap();
    python("prepare", dir.path());
    for dtype in ["torch.float32", "torch.float16", "torch.bfloat16"] {
        let root = dir.path().join(dtype);
        let input = root.join("base");
        let plan = Qwen35HybridWidenPlan::zero_widen_identity(
            2,
            2,
            128,
            OutputStrategy::CopyUnmodifiedShards,
        )
        .into_patch_plan(&input)
        .unwrap();
        apply_checkpoint_patch(&input, &root.join("wide"), &plan).unwrap();
    }
    python("verify", dir.path());
}
