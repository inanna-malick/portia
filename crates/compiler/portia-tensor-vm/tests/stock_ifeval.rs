use portia_tensor_vm::{
    compile_tensor_vm_from_tokenizer_json,
    in_weight::ifeval::{IFEvalLexicalMachine, IfevalPorts},
    NormWeightKind, ReferenceTensorVm, TensorVmConfig,
};
use safetensors_surgeon::Qwen35GeometryWitness;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn stock(action: &str, dir: &Path) {
    let python = std::env::var_os("PORTIA_PYTHON").unwrap_or_else(|| "python3".into());
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/stock_ifeval.py");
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
    assert!(status.success(), "stock HF {action}");
}

#[test]
fn persistent_rules_survive_a_thousand_tokens_and_stock_cached_generation() {
    exercise(false);
}

#[test]
fn split_subwords_lower_to_the_bounded_native_transition_stack() {
    exercise(true);
}

fn exercise(split: bool) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base");
    fs::create_dir(&base).unwrap();
    let mut pieces: Vec<String> = (0..10).map(|i| i.to_string()).collect();
    pieces.extend(
        [
            " ",
            "-",
            ".",
            " no",
            " comma",
            " in",
            " lowercase",
            " uppercase",
            " fruit",
            " mixed",
            " reply",
            "abc",
            "ABC",
            "Xx,",
            ",",
            "<|im_start|>",
            "user\n",
            "assistant\n",
            "<|im_end|>",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    if split {
        pieces.retain(|s| s != " lowercase");
        pieces.extend([" lower".into(), "case".into()]);
    }
    let vocab: BTreeMap<_, _> = pieces
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    let added:Vec<_>=pieces.iter().enumerate().map(|(i,s)|json!({"id":i,"content":s,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":s.starts_with("<|")})).collect();
    let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},"model":{"type":"WordLevel","vocab":vocab,"unk_token":"0"}});
    fs::write(base.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let bundle = compile_tensor_vm_from_tokenizer_json(
        &base.join("tokenizer.json"),
        TensorVmConfig::ifeval_universal(NormWeightKind::OnePlusOffset),
    )
    .unwrap();
    let machine = IFEvalLexicalMachine::compile(&bundle).unwrap();
    let n = machine.transitions()[0].len();
    let h = (1 + n + 2 * machine.state_masks().len() + 3)
        .next_power_of_two()
        .max(64);
    let ports = IfevalPorts {
        first: 0,
        unit: 1.,
        ballast: 128.,
    };
    let horizon = if split { 13 } else { 1024 };
    let linear_layers = if split { 13 } else { 3 };
    fs::write(dir.path().join("abi.json"),json!({"horizon":horizon,"linear_layers":linear_layers,"classes":machine.token_classes(),"token_mask":machine.token_masks(),"states":machine.state_masks().len(),"width":h,"num_classes":n,"ports":ports}).to_string()).unwrap();
    stock("prepare", dir.path());
    let (_, layout) = machine
        .lower(&Qwen35GeometryWitness::read(&base).unwrap(), ports)
        .unwrap();
    let bad = IfevalPorts { first: 1, ..ports };
    assert!(bundle
        .export_qwen35_ifeval(&base, &dir.path().join("bad"), bad)
        .is_err());
    let out = dir.path().join("wide");
    let receipt = bundle.export_qwen35_ifeval(&base, &out, ports).unwrap();
    assert_eq!(receipt.persistent, !split);
    assert_eq!(receipt.max_sequence_tokens, horizon);
    let mut tests = Vec::new();
    let mut scenarios = vec![
        vec![" no", " comma"],
        vec![" no", " fruit", " comma"],
        vec![" in", " lowercase"],
        vec![" in", " uppercase"],
        vec![" in", " lowercase", " in", " uppercase"],
        vec![" no", " comma", " in", " lowercase"],
        vec![" mixed"],
    ];
    let mut long = vec![" no", " comma", " in", " lowercase"];
    if !split {
        long.resize(1016, " mixed");
        scenarios.push(long);
    }
    for words in scenarios {
        let mut prompt = vec!["<|im_start|>", "user\n", " reply"];
        for word in words {
            if split && word == " lowercase" {
                prompt.extend([" lower", "case"]);
            } else {
                prompt.push(word);
            }
        }
        prompt.extend(["<|im_end|>", "<|im_start|>", "assistant\n"]);
        let ids = prompt.iter().map(|s| vocab[*s] as u32).collect::<Vec<_>>();
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let mut state = 0;
        for &t in &ids {
            vm.step_batch(&[t]).unwrap();
            state = machine.transitions()[state][machine.token_classes()[t as usize]];
        }
        let mask = vm.current_step_output().constraint_mask.remove(0);
        for (t, candidate) in pieces.iter().enumerate() {
            assert_eq!(
                mask[t],
                machine.state_masks()[state] & machine.token_masks()[t] == 0,
                "{prompt:?} {candidate}"
            );
        }
        tests.push(json!({"text":prompt.concat(),"ids":ids,"allowed":mask}));
    }
    fs::write(
        dir.path().join("cases.json"),
        serde_json::to_vec(&tests).unwrap(),
    )
    .unwrap();
    stock("verify", dir.path());
    let mut config: Value =
        serde_json::from_slice(&fs::read(base.join("config.json")).unwrap()).unwrap();
    config["max_position_embeddings"] = json!(layout.max_sequence_tokens + 1);
    fs::write(base.join("config.json"), config.to_string()).unwrap();
    assert!(bundle
        .export_qwen35_ifeval(&base, &dir.path().join("over"), ports)
        .unwrap_err()
        .to_string()
        .contains("context length"));
}
