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

#[test]
fn stock_generate_matches_reference_integer_emissions() {
    verify_decimal(
        DecimalProgram::IntegerAlu {
            operand_digits: IntegerOperandWidth::TwoDigits,
        },
        320,
        24,
        &[
            "12+34=",
            "12 + 34 =",
            "99+99=",
            "90-27=",
            "15-42=",
            "3-3=",
            "0*97=",
            "12*25=",
            "99*99=",
            "84/12=",
            "72/3=",
            "98/1=",
        ],
        &[
            "12+34", "33/0=", "7/2=", "999+1=", "turn=", "-1+9=", "4*12+3=", "1.2+3=",
        ],
    );
}

#[test]
fn emitted_digits_commit_native_long_division_remainders() {
    verify_decimal(
        DecimalProgram::DigitSerialDivision {
            dividend_digits: std::num::NonZeroUsize::new(7).unwrap(),
        },
        512,
        32,
        &[
            "8/2=",
            "72/3=",
            "10000/8=",
            "2287720/2=",
            "2287720 / 2 =",
            "7999992/8=",
            "0/7=",
            "9876543/1=",
            "8888886/9=",
            "9000000/9=",
            "1111000/8=",
        ],
        &[
            "12/0=",
            "91/8=",
            "12345678/2=",
            "997/3=",
            "7+8=",
            "-72/3=",
            "1+72/3=",
        ],
    );
}

use portia_tensor_vm::in_weight::decimal::{
    decimal_symbol, DecimalDeployment, DecimalPorts, DecimalProgram, DecimalReadout,
    IntegerOperandWidth,
};
use portia_tensor_vm::{
    build_qwen_single_digit_vocab, compile_tensor_vm_bundle, ReferenceTensorVm, TensorVmConfig,
};

fn verify_decimal(
    program: DecimalProgram,
    width: usize,
    depth: usize,
    valid: &[&str],
    disarmed: &[&str],
) {
    let dir = tempfile::tempdir().unwrap();
    let entries = build_qwen_single_digit_vocab();
    let bundle = compile_tensor_vm_bundle(&entries, TensorVmConfig::default()).unwrap();
    let encode = |s: &str| bundle.lexer.encode_text_greedy(s).unwrap();
    let pieces: Vec<_> = entries
        .iter()
        .map(|e| std::str::from_utf8(&e.piece_bytes).unwrap())
        .collect();
    let symbols: Vec<_> = entries
        .iter()
        .map(|e| decimal_symbol(&e.piece_bytes))
        .collect();
    let digits: Vec<_> = (0..10).map(|n| encode(&n.to_string())[0]).collect();
    let stop = entries.iter().find(|e| e.is_stop).unwrap().token_id;
    let epsilon = match program {
        DecimalProgram::IntegerAlu { .. } => 0.0005_f32,
        DecimalProgram::DigitSerialDivision { .. } => 1e-6_f32,
    };
    let constant_level = (width as f32 * (1.0 - epsilon)).sqrt();
    let abi = serde_json::json!({"width":width,"depth":depth,"epsilon":epsilon,"constant":constant_level,"pieces":pieces,"symbols":symbols,
        "digits":digits,"minus":encode(" -")[0],"space":encode(" ")[0],"stop":stop});
    std::fs::write(
        dir.path().join("ports.json"),
        serde_json::to_vec(&abi).unwrap(),
    )
    .unwrap();
    stock_hf("prepare_decimal", dir.path());
    let ports = DecimalPorts {
        constant: 18,
        lexical_start: 0,
        workspace_start: 23,
        unit: 1e-6,
        constant_level,
        readout: DecimalReadout {
            digit: 19,
            emitting_digit: 20,
            minus: 21,
            space: 22,
        },
    };
    let tables = dir.path().join("vm_tables");
    bundle.save_to_dir(&tables).unwrap();
    let reloaded = portia_tensor_vm::TensorVmBundle::load_from_dir(&tables).unwrap();
    if matches!(program, DecimalProgram::IntegerAlu { .. }) {
        use std::io::{Read, Seek, SeekFrom, Write};
        let candidate = dir.path().join("should_not_publish");
        let source = dir.path().join("base");
        let validate = |source: &Path, message: &str| {
            let err = reloaded
                .export_qwen35_decimal(source, &candidate, ports, program)
                .err()
                .unwrap();
            assert!(err.to_string().contains(message), "{err}");
            assert!(!candidate.exists());
        };
        validate(&dir.path().join("unprepared"), "uncalibrated native port");
        validate(
            &dir.path().join("bf16_source"),
            "requires FP32 checkpoint ports",
        );
        for (name, cell) in [
            ("model.embed_tokens.weight", digits[1] as usize * width + 1),
            (
                "lm_head.weight",
                digits[2] as usize * width + ports.readout.digit,
            ),
            ("model.layers.0.linear_attn.out_proj.weight", 0),
            ("model.layers.0.input_layernorm.weight", 0),
        ] {
            let (shard, _, start, info) =
                safetensors_surgeon::resolve_checkpoint_tensor_shard(&source, &[name]).unwrap();
            let position = start + info.data_offsets.0 as u64 + (cell * 4) as u64;
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(shard)
                .unwrap();
            let mut observed = [0u8; 4];
            file.seek(SeekFrom::Start(position)).unwrap();
            file.read_exact(&mut observed).unwrap();
            file.seek(SeekFrom::Start(position)).unwrap();
            file.write_all(&31.25_f32.to_le_bytes()).unwrap();
            validate(&source, name);
            file.seek(SeekFrom::Start(position)).unwrap();
            file.write_all(&observed).unwrap();
        }
    }
    let deployment = reloaded
        .export_qwen35_decimal(
            &dir.path().join("base"),
            &dir.path().join("alu"),
            ports,
            program,
        )
        .unwrap();
    let mut cases = Vec::new();
    for &expr in valid {
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let (_, emits) = vm.run_lane0_autoregressive_chunks(&[expr]).unwrap();
        assert_eq!(emits.len(), 1, "{expr}");
        cases.push(serde_json::json!({"text":expr,"prompt":encode(expr),"answer":emits[0]}));
    }
    let disarmed: Vec<_> = disarmed.iter().map(|s| encode(s)).collect();
    let mut report = serde_json::json!({"valid":cases,"disarmed":disarmed});
    let wrong_prefixes: &[&str] = match program {
        DecimalProgram::IntegerAlu { .. } => &["12+34=A", "12+34= 1", "15-42= 2"],
        DecimalProgram::DigitSerialDivision { .. } => &["72/3=A", "72/3= 1", "9900/9= 121"],
    };
    report["wrong_prefixes"] =
        serde_json::json!(wrong_prefixes.iter().map(|s| encode(s)).collect::<Vec<_>>());
    if let DecimalDeployment::DigitSerialDivision(registers) = deployment {
        let steps: Vec<_> = [
            ("72/3= 2", 0, 1),
            ("8888886/9= 9", 0, 7),
            ("8888886/9= 98", 1, 6),
            ("8888886/9= 987", 0, 5),
        ]
        .iter()
        .map(|(prompt, parity, remainder)| {
            serde_json::json!({
                "prefix": encode(prompt), "parity": parity, "remainder": remainder
            })
        })
        .collect();
        report["carry"] = serde_json::json!({"steps": steps, "wrong":encode("9900/9= 121"),
            "reset":encode("9900/9= 121\n72/3="), "reset_output": encode(" 24"),
            "layer":registers.remainder_layer,"invalid_layer":registers.invalid_prefix_layer, "ballast": true, "sum_gain": registers.cache_sum_gain});
    }
    std::fs::write(
        dir.path().join("cases.json"),
        serde_json::to_vec(&report).unwrap(),
    )
    .unwrap();
    stock_hf("verify_decimal", dir.path());
}
