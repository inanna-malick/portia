use portia_tensor_vm::in_weight::{HouseholderRam, RamAddressPort, RamValuePort};
use safetensors_surgeon::{apply_checkpoint_patch, OutputStrategy, Qwen35GeometryWitness};
use std::{path::Path, process::Command};

fn stock_hf(action: &str, dir: &Path) {
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../foundation/safetensors-surgeon/tests/hf_qwen35.py");
    let status = Command::new(python)
        .arg("-I")
        .arg(script)
        .arg(action)
        .arg(dir)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .status()
        .unwrap();
    assert!(status.success(), "stock Hugging Face {action} failed");
}

#[test]
fn two_registers_hold_and_recover_via_stock_generate() {
    let dir = tempfile::tempdir().unwrap();
    stock_hf("prepare_ram", dir.path());
    let base = dir.path().join("base");
    let geometry = Qwen35GeometryWitness::read(&base).unwrap();
    let ram = HouseholderRam {
        addresses: vec![
            RamAddressPort {
                write_wire: 0,
                read_wire: 2,
            },
            RamAddressPort {
                write_wire: 1,
                read_wire: 3,
            },
        ],
        values: (0..3)
            .map(|i| RamValuePort {
                input_wire: 4 + i,
                output_wire: 7 + i,
            })
            .collect(),
    };
    let plan = ram
        .lower(&geometry, 0, OutputStrategy::CopyUnmodifiedShards)
        .unwrap();
    apply_checkpoint_patch(
        &base,
        &dir.path().join("ram"),
        &plan.into_patch_plan(&base).unwrap(),
    )
    .unwrap();
    stock_hf("verify_ram", dir.path());
}
