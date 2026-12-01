use portia_tensor_vm::{
    compile_tensor_vm_from_tokenizer_json,
    in_weight::ifeval::{IfevalPorts, NativeIfevalProgram},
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
    exercise(Fixture::Persistent);
}

#[test]
fn split_subwords_lower_to_the_bounded_native_transition_stack() {
    exercise(Fixture::Split);
}

#[test]
fn raw_postscript_and_layout_counters_gate_stock_eos() {
    exercise(Fixture::Layout);
}

#[test]
fn raw_numerical_prompt_changes_stock_eos_at_the_requested_word_count() {
    exercise(Fixture::PromptWords);
}

#[test]
fn raw_sentence_target_tracks_the_reference_stop_bonus() {
    exercise(Fixture::PromptSentences);
}

#[derive(Clone, Copy, PartialEq)]
enum Fixture {
    Persistent,
    Split,
    Layout,
    PromptWords,
    PromptSentences,
}

fn exercise(fixture: Fixture) {
    let split = fixture == Fixture::Split;
    let layout_rules = fixture == Fixture::Layout;
    let numeric = matches!(fixture, Fixture::PromptWords | Fixture::PromptSentences);
    let unit = if fixture == Fixture::PromptSentences {
        " sentences"
    } else {
        " words"
    };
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
    if layout_rules || numeric {
        pieces.retain(|s| {
            !matches!(
                s.as_str(),
                " no" | " comma" | " in" | " lowercase" | " uppercase"
            )
        });
    }
    if numeric {
        pieces.extend(
            [" at least", unit, " neat.", " 2", " 3"]
                .into_iter()
                .map(str::to_owned),
        );
    }
    if layout_rules {
        pieces.extend([
            " a".into(),
            " postscript".into(),
            "P.".into(),
            "S.".into(),
            " neat.".into(),
        ]);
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
    let mut config = TensorVmConfig::ifeval_universal(NormWeightKind::OnePlusOffset);
    if layout_rules {
        config.constraints.min_words_before_stop = Some(2);
        config.constraints.min_sentences_before_stop = Some(1);
    }
    let bundle =
        compile_tensor_vm_from_tokenizer_json(&base.join("tokenizer.json"), config).unwrap();
    let horizon = if numeric {
        14
    } else if split || layout_rules {
        16
    } else {
        1024
    };
    let linear_layers = if fixture == Fixture::Persistent {
        3
    } else {
        horizon
    };
    let machine = NativeIfevalProgram::compile(&bundle, horizon).unwrap();
    let n = machine.transitions()[0].len();
    let h = (1 + n + 2 * machine.state_wires() + if layout_rules || numeric { 4 } else { 3 })
        .next_power_of_two()
        .max(64);
    let ports = IfevalPorts {
        first: 0,
        unit: 1.,
        ballast: 128.,
    };
    let ranking = if numeric {
        vec!["<|im_end|>", " neat.", "0"]
    } else if layout_rules {
        vec!["<|im_end|>", " neat.", "P.", "0"]
    } else {
        vec!["Xx,", ",", "ABC", "abc", "0"]
    };
    let ranks = ranking.iter().map(|s| vocab[*s]).collect::<Vec<_>>();
    let abi = json!({
        "ranking": ranks,
        "readouts": if layout_rules || numeric {4} else {3},
        "horizon": horizon,
        "linear_layers": linear_layers,
        "classes": machine.token_classes(),
        "token_mask": machine.token_masks(),
        "state_wires": machine.state_wires(),
        "width": h,
        "num_classes": n,
        "ports": ports,
    });
    fs::write(dir.path().join("abi.json"), abi.to_string()).unwrap();
    stock("prepare", dir.path());
    let (_, layout) = machine
        .lower(&Qwen35GeometryWitness::read(&base).unwrap(), ports)
        .unwrap();
    let bad = IfevalPorts { first: 1, ..ports };
    assert!(bundle
        .export_qwen35_ifeval(&base, &dir.path().join("bad"), bad)
        .is_err());
    if fixture == Fixture::PromptWords {
        let mut mismatched = bundle.clone();
        mismatched.lexer.lexer_table[0] ^= 1;
        assert!(mismatched
            .export_qwen35_ifeval(&base, &dir.path().join("wrong-lexer"), ports)
            .unwrap_err()
            .to_string()
            .contains("compiled lexer"));
    }
    let out = dir.path().join("wide");
    let receipt = bundle.export_qwen35_ifeval(&base, &out, ports).unwrap();
    assert_eq!(receipt.persistent, fixture == Fixture::Persistent);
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
    if fixture == Fixture::Persistent {
        long.resize(1016, " mixed");
        scenarios.push(long);
    }
    let prompts = if numeric {
        vec![
            (vec![" at least", " 2", unit], vec![" neat."]),
            (vec![" at least", " 2", unit], vec![" neat.", " neat."]),
            (vec![" at least", " 3", unit], vec![" neat.", " neat."]),
            (
                vec![" at least", " 3", unit],
                vec![" neat.", " neat.", " neat."],
            ),
            (vec![" 3", unit], vec![]),
            (vec![" at least", " 2", "3", unit], vec![" neat.", " neat."]),
        ]
    } else if layout_rules {
        vec![
            (vec![" mixed"], vec![]),
            (vec![" mixed"], vec![" neat.", " neat."]),
            (vec![" a", " postscript"], vec![" neat.", " neat."]),
            (
                vec![" a", " postscript"],
                vec![" neat.", " neat.", "P.", "S."],
            ),
            (
                vec![" a", " fruit", " postscript"],
                vec![" neat.", " neat."],
            ),
        ]
    } else {
        scenarios.into_iter().map(|s| (s, vec![])).collect()
    };
    for (scenario, (words, answer)) in prompts.into_iter().enumerate() {
        let mut prompt = vec!["<|im_start|>", "user\n", " reply"];
        for word in words {
            if split && word == " lowercase" {
                prompt.extend([" lower", "case"]);
            } else {
                prompt.push(word);
            }
        }
        prompt.extend(["<|im_end|>", "<|im_start|>", "assistant\n"]);
        prompt.extend(answer);
        let ids = prompt.iter().map(|s| vocab[*s] as u32).collect::<Vec<_>>();
        assert!(
            ids.len() + 2 <= horizon,
            "prompt and completion exceed the declared context"
        );
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let mut state = 0;
        for &t in &ids {
            vm.step_batch(&[t]).unwrap();
            state = machine.transitions()[state][machine.token_classes()[t as usize]];
        }
        let mask = vm.current_step_output().constraint_mask.remove(0);
        if numeric {
            assert_eq!(
                mask[vocab["<|im_end|>"]],
                [
                    false,
                    true,
                    false,
                    true,
                    fixture == Fixture::PromptWords,
                    false
                ][scenario],
                "incorrect reference bound: {prompt:?}"
            );
        }
        if layout_rules {
            assert_eq!(
                mask[vocab["<|im_end|>"]],
                [false, true, false, true, true][scenario],
                "unexpected reference stop obligation for {prompt:?}"
            );
        }
        for (t, candidate) in pieces.iter().enumerate() {
            assert_eq!(
                mask[t],
                machine.state_masks()[state] & machine.token_masks()[t] == 0,
                "{prompt:?} {candidate}"
            );
        }
        let mut expected = Vec::new();
        for _ in 0..2 {
            let permitted = vm.current_step_output().constraint_mask.remove(0);
            let next = *ranks.iter().find(|&&t| permitted[t]).unwrap();
            expected.push(next);
            if next == vocab["<|im_end|>"] {
                break;
            }
            vm.step_batch(&[next as u32]).unwrap();
        }
        tests.push(json!({"text":prompt.concat(),"ids":ids,"allowed":mask,"expected":expected}));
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
