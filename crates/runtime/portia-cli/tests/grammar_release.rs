//! Exercise the ordinary compiler and deployment verifier with a tiny installed checkpoint.
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::wire::{
    deployment::{BankProtocol, BankRoutingPlan, InstalledSubstrate},
    fitting::FitDisposition,
    WireCartridgeManifestJson,
};
use portia_core::{CartridgeBank, ComputeDtype, GrammarCartridgeSpec, Mode};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn fixture(checkpoint: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(checkpoint)?;
    fs::write(
        checkpoint.join("config.json"),
        serde_json::to_vec(
            &json!({"_name_or_path":"Qwen/Qwen3.5-0.8B-Base","model_type":"qwen3_5","text_config":{"intermediate_size":4}}),
        )?,
    )?;
    let mut vocab: BTreeMap<String, usize> =
        (0..256).map(|v| (format!("<0x{v:02X}>"), v)).collect();
    vocab.insert("<|endoftext|>".into(), 256);
    fs::write(
        checkpoint.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0", "model":{"type":"BPE","byte_fallback":true,"vocab":vocab,"merges":[]},
            "decoder":{"type":"ByteFallback"},
            "added_tokens":[{"id":256,"content":"<|endoftext|>","special":true,"normalized":false,"lstrip":false,"rstrip":false,"single_word":false}]
        }))?,
    )?;
    let data = TensorView::new(Dtype::BF16, vec![1, 1], &[0, 0])?;
    serialize_to_file(
        [("model.layers.0.mlp.gate_proj.weight", data)],
        None,
        &checkpoint.join("model.safetensors"),
    )?;
    Ok(())
}

#[test]
fn native_grammar_compiles_without_tensor_receipts_and_binds_every_reachable_bank(
) -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let checkpoint = root.join("snapshots").join("bounded");
    fixture(&checkpoint)?;
    let protocol = BankProtocol::QwenPreThinkWithPlan;
    let routes = BankRoutingPlan {
        protocol,
        steered_banks: Default::default(),
        declared_base_passthrough_banks: protocol.reachable_banks(),
    };
    let key = compute_snapshot_compatibility_key(
        &checkpoint,
        Some("Qwen/Qwen3.5-0.8B-Base"),
        ComputeDtype::Bfloat16,
        None,
    )?;
    let substrate = InstalledSubstrate::read(&checkpoint)?;
    let grammars = BTreeMap::from([(
        Mode::Read,
        GrammarCartridgeSpec::LarkGrammar("start: \"a\"".into()),
    )]);
    let mut input = json!({
        "lowered_circuit_plan_v2":{
            "schema_version":"portia-circuit-plan-v2","placement":{"placement_kind":"dynamic_runtime_span"},
            "domain_spec":{"domain":"custom","domain_name":"native grammar","metadata":{}},
            "topology":{"compatibility":key,"rmsnorm_convention":"one_plus_offset","query_layout":"interleaved_output_gate","layer_attention_kinds":["full_gqa"],"tie_word_embeddings":true,"passthrough_rotary_dim":0},
            "fitting":{"grammar_only":{"mode_grammars":grammars}},"bank_routing":routes
        },
        "checkpoint_revision":"bounded","fit_evidence":{"stages":{},"installed_substrate_sha256":substrate.sha256}
    });
    let path = root.join("capture.json");
    let out = root.join("released.json");
    let invoke = |data: &Value, flags: &[&str]| -> anyhow::Result<std::process::Output> {
        fs::write(&path, serde_json::to_vec(data)?)?;
        Ok(Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args(["compile", "--input-json"])
            .arg(&path)
            .args([
                "--compilation-mode",
                "release-sealed",
                "--installed-checkpoint",
            ])
            .arg(&checkpoint)
            .arg("--out-json")
            .arg(&out)
            .args(flags)
            .env("PORTIA_PYTHON", root.join("nonexistent-tensor-process"))
            .output()?)
    };
    let result = invoke(&input, &[])?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = fs::read(&out)?;
    let manifest = WireCartridgeManifestJson::from_json_str(std::str::from_utf8(&bytes)?)?;
    assert_eq!(manifest.mode_grammars, grammars);
    let actual = manifest.compilation.as_ref().unwrap();
    assert!(
        actual.numerical.is_none()
            && actual.worlds().fit.is_empty()
            && actual.worlds().guard.is_empty()
    );
    assert!(
        matches!(&actual.stages["native_grammar"],FitDisposition::GrammarOnly{grammar_sha256} if grammar_sha256==&routes.grammar_sha256(&grammars)?)
    );
    let release = manifest.bank_release.as_ref().unwrap();
    release.installed_substrate.verify_at(&checkpoint)?;
    for phase in protocol.reachable_banks() {
        assert_eq!(release.resolve(phase)?, CartridgeBank::Base);
    }
    assert!(manifest.banks.is_empty() && manifest.widened_slots == 0);
    assert!(!root.join("released.json.fit").exists());
    let mut forged: Value = serde_json::from_slice(&bytes)?;
    forged["mode_grammars"] = json!({});
    assert!(WireCartridgeManifestJson::from_json_str(&forged.to_string()).is_err());
    for (field, value) in [
        (
            "/lowered_circuit_plan_v2/fitting/grammar_only/mode_grammars",
            json!({"Read":{"kind":"lark_grammar","spec":"start: undefined_symbol"}}),
        ),
        (
            "/fit_evidence/installed_substrate_sha256",
            json!("a".repeat(64)),
        ),
        (
            "/lowered_circuit_plan_v2/bank_routing/declared_base_passthrough_banks",
            json!([]),
        ),
    ] {
        let mut altered = input.clone();
        *altered.pointer_mut(field).unwrap() = value;
        assert!(!invoke(&altered, &[])?.status.success(), "{field}");
    }
    assert!(!invoke(&input, &["--emit-fit-request"])?.status.success());
    input["positive_activations"] = json!([[1.0]]);
    assert!(!invoke(&input, &[])?.status.success());
    assert_eq!(bytes, fs::read(&out)?);
    Ok(())
}
