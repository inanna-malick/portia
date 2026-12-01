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
fn continuation_preference_disarms_the_native_eos_rescue() {
    exercise(Fixture::LayoutContinue);
}

#[test]
fn raw_numerical_prompt_changes_stock_eos_at_the_requested_word_count() {
    exercise(Fixture::PromptWords);
}

#[test]
fn raw_sentence_target_tracks_the_reference_stop_bonus() {
    exercise(Fixture::PromptSentences);
}

#[test]
fn unsupported_instruction_reports_its_rule_and_physical_token() {
    let mut vocab = portia_tensor_vm::build_qwen_single_digit_vocab()
        .into_iter()
        .filter(|entry| {
            matches!(
                entry.piece_bytes.as_slice(),
                [b'0'..=b'9' | b' ' | b'-' | b'.']
            )
        })
        .enumerate()
        .map(|(i, mut entry)| {
            entry.token_id = i as u32;
            entry
        })
        .collect::<Vec<_>>();
    let token = vocab.len() as u32;
    vocab.push(portia_tensor_vm::VocabTokenEntry {
        token_id: token,
        piece_bytes: b" valid json".to_vec(),
        is_special: false,
        is_stop: false,
    });
    let cfg = TensorVmConfig::ifeval_universal(NormWeightKind::OnePlusOffset);
    let bundle = portia_tensor_vm::compile_tensor_vm_bundle(&vocab, cfg).unwrap();
    let err = NativeIfevalProgram::compile(&bundle, 1).unwrap_err();
    assert!(
        matches!(&err,portia_tensor_vm::TensorVmError::UnsupportedNativeIfeval { rules, token:id,.. }
        if *id==token && rules.contains(&portia_tensor_vm::PromptRuleId::JsonFormat)),
        "{err:?}"
    );
}

#[derive(Clone, Copy, PartialEq)]
enum Fixture {
    Persistent,
    Split,
    Layout,
    LayoutContinue,
    PromptWords,
    PromptSentences,
}

fn exercise(fixture: Fixture) {
    let split = fixture == Fixture::Split;
    let layout_rules = matches!(fixture, Fixture::Layout | Fixture::LayoutContinue);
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
            "\n".into(),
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
    let h = (1
        + n
        + 2 * machine.state_wires()
        + machine.rescue_tokens().len()
        + if layout_rules || numeric { 4 } else { 3 })
    .next_power_of_two()
    .max(64);
    if fixture == Fixture::PromptWords {
        // Fixed input and output wiring for the stock counter checkpoint.
        assert_eq!((h, horizon, n, machine.state_wires()), (64, 14, 26, 11));
        assert_eq!(
            machine.token_classes(),
            &[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15, 15, 16, 11, 17, 18, 19,
                20, 21, 22, 23, 24, 25
            ]
        );
        assert_eq!(
            machine.token_masks(),
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 2, 7, 1, 8, 4, 4, 8, 4, 4, 4, 0,
                0
            ]
        );
        assert!(machine.rescue_tokens().is_empty());
    }
    let ports = IfevalPorts {
        first: 0,
        unit: 1.,
        ballast: 128.,
    };
    let ranking = if fixture == Fixture::LayoutContinue {
        vec![" neat.", "<|im_end|>", "P.", "0"]
    } else if numeric {
        vec!["<|im_end|>", " neat.", "0"]
    } else if layout_rules {
        vec!["<|im_end|>", " neat.", "P.", "0"]
    } else {
        vec!["Xx,", ",", "ABC", "abc", "0"]
    };
    let ranks = ranking.iter().map(|s| vocab[*s]).collect::<Vec<_>>();
    let mut base_logits = vec![0.0; pieces.len()];
    for (i, &token) in ranks.iter().enumerate() {
        base_logits[token] = (ranks.len() - i) as f32;
    }
    let raw = [base_logits];
    let abi = json!({
        "ranking": ranks,
        "readouts": if layout_rules || numeric {4} else {3},
        "horizon": horizon,
        "linear_layers": linear_layers,
        "classes": machine.token_classes(),
        "token_mask": machine.token_masks(),
        "state_wires": machine.state_wires(),
        "rescue_tokens": machine.rescue_tokens(),
        "width": h,
        "num_classes": n,
        "ports": ports,
    });
    fs::write(dir.path().join("abi.json"), abi.to_string()).unwrap();
    stock("prepare", dir.path());
    let layout = machine
        .layout(&Qwen35GeometryWitness::read(&base).unwrap(), ports)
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
        if fixture == Fixture::LayoutContinue && scenario != 2 {
            continue;
        }
        let budget = if layout_rules && scenario == 2 { 6 } else { 2 };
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
            ids.len() + budget <= horizon,
            "prompt and completion exceed the declared context"
        );
        let mut vm = ReferenceTensorVm::new(bundle.clone(), 1);
        let mut state = 0;
        for &t in &ids {
            vm.arm_eos_rescue_from_logits(&raw, &[true]);
            vm.step_batch(&[t]).unwrap();
            state = machine.transitions()[state][machine.token_classes()[t as usize]];
        }
        let mut observed = vm.arm_eos_rescue_from_logits(&raw, &[true]);
        let forced = observed.emit_active[0].then_some(observed.emitted_tokens[0] as usize);
        let mask = observed.constraint_mask.remove(0);
        if layout_rules && scenario == 2 {
            assert_eq!(
                forced.is_some(),
                fixture == Fixture::Layout,
                "EOS-first base must enter the compiled postscript drain"
            );
        }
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
                forced == Some(t) || machine.state_masks()[state] & machine.token_masks()[t] == 0,
                "{prompt:?} {candidate}"
            );
        }
        let mut expected = Vec::new();
        for _ in 0..budget {
            let output = vm.arm_eos_rescue_from_logits(&raw, &[true]);
            let next = if output.emit_active[0] {
                output.emitted_tokens[0] as usize
            } else {
                *ranks
                    .iter()
                    .find(|&&t| output.constraint_mask[0][t])
                    .unwrap()
            };
            expected.push(next);
            if next == vocab["<|im_end|>"] {
                break;
            }
            vm.step_batch(&[next as u32]).unwrap();
        }
        if fixture == Fixture::Layout && scenario == 2 {
            assert_eq!(expected.last(), Some(&vocab["<|im_end|>"]));
            assert!(expected.contains(&vocab["P."]) && expected.contains(&vocab["S."]));
        }
        tests.push(json!({"text":prompt.concat(),"ids":ids,"allowed":mask,"forced":forced,"budget":budget,"expected":expected}));
    }
    fs::write(
        dir.path().join("cases.json"),
        serde_json::to_vec(&tests).unwrap(),
    )
    .unwrap();
    stock("verify", dir.path());
    if fixture == Fixture::Layout {
        let generation = base.join("generation_config.json");
        let saved = fs::read(&generation).unwrap();
        fs::write(
            &generation,
            json!({"eos_token_id":[vocab[" neat."]]}).to_string(),
        )
        .unwrap();
        assert!(bundle
            .export_qwen35_ifeval(&base, &dir.path().join("wrong-eos"), ports)
            .unwrap_err()
            .to_string()
            .contains("stock IFEval EOS"));
        fs::write(generation, saved).unwrap();
    }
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
