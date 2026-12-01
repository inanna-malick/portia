use super::cue_and_fit_bank::run_cue_cmd_with_executor;
use super::harvest_support::{rows_bf16_separable, rows_l2_distinct};
use super::*;
use crate::category::stream_epochs::LiveTwinEpochExecutor;
use crate::wsm_cmd::bf16_gate::MIN_LIVE_BF16_SILENCE_PREFIXES;
use crate::wsm_cmd::custody_runner::HashedCustodyItemVerdict;
use clap::Parser;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use portia_worlds_extra::category::{CategoryPartition, GenerationTokenBudget, ObservedStopReason};
use portia_runtime::StdioQwenWorkerClient;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Parser, Debug)]
struct TestCli {
    #[command(subcommand)]
    sub: WsmSubcommand,
}

#[test]
fn parses_custody_eval_cli_and_rejects_unknown_suite() {
    let cli = TestCli::try_parse_from([
        "test",
        "custody-eval",
        "--wsm-repo-dir",
        "/tmp/wsm",
        "--checkpoint-dir",
        "/tmp/ckpt",
        "--custody-root",
        "/tmp/custody",
        "--campaign-id",
        "camp0",
        "--arm-slug",
        "stock",
        "--suite",
        "unknown_suite_xyz",
        "--control-arm",
        "base=verdicts_base.json",
        "--save-verdicts-json",
        "saved/arm_verdicts.json",
        "--out-aggregate-json",
        "/tmp/out.json",
    ])
    .unwrap();
    let err = execute_wsm_subcommand(cli.sub).unwrap_err();
    assert!(err.to_string().contains("unrecognized WSM suite"), "{err}");
}

#[test]
fn stream_partition_defaults_to_internal_dev_even_with_independent_renderer() {
    let cli = TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        "/tmp/stream_run",
        "--independent-renderer",
    ])
    .unwrap();
    let WsmSubcommand::Stream {
        independent_renderer,
        partition,
        ..
    } = cli.sub
    else {
        panic!("expected Stream subcommand");
    };
    assert!(independent_renderer);
    assert_eq!(
        parse_wsm_stream_partition(&partition).unwrap(),
        CategoryPartition::InternalDev
    );
    assert_eq!(
        parse_wsm_stream_partition("fresh").unwrap(),
        CategoryPartition::InternalFresh
    );
    assert!(parse_wsm_stream_partition("calib").is_err());
}

#[test]
fn qwen3_prompt_framing_and_manifest_bank_selection_match_contract() {
    let raw = prompt::CheckpointChatTemplateStyle::new(None, false, Some("Qwen/Qwen3-0.6B-Base")).unwrap();
    let chat = prompt::CheckpointChatTemplateStyle::new(None, false, Some("Qwen/Qwen3-0.6B")).unwrap();
    assert_eq!(raw.render_prompt("Solve x + 1 = 2.", "").unwrap(), "Solve x + 1 = 2.");
    assert_eq!(raw.render_prompt("Solve.", "Answer: ").unwrap(), "Solve.\nAnswer: ");
    assert_eq!(chat.render_prompt("Restricted.", "Refusal: ").unwrap(),
        "<|im_start|>user\nRestricted.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nRefusal: ");

    let slot = WireSlotEntryJson {
        slot_lo: 16,
        slot_hi: 18,
        w_gate: vec![vec![0.0; 4]; 2],
        w_up: vec![vec![0.0; 4]; 2],
        w_down: vec![vec![0.0; 2]; 4],
        ..Default::default()
    };
    let static_manifest = WireCartridgeManifestJson {
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(LayerIndex::new(0), vec![slot.clone()])]),
        ..Default::default()
    };
    assert_eq!(
        select_active_bank_from_manifest(Some(&static_manifest), None, false).unwrap(),
        CartridgeBank::Base
    );

    let single_bank = CartridgeBank::ModePayload(Mode::Result);
    let bank_key = WireBankKey::from(single_bank);
    let named_manifest = WireCartridgeManifestJson {
        base_intermediate_size: 16,
        widened_slots: 2,
        banks: BTreeMap::from([(bank_key, BTreeMap::from([(LayerIndex::new(0), vec![slot])]))]),
        ..Default::default()
    };
    assert_eq!(
        select_active_bank_from_manifest(Some(&named_manifest), None, false).unwrap(),
        single_bank
    );
    assert_eq!(
        select_active_bank_from_manifest(Some(&named_manifest), Some(CartridgeBank::Base), false)
            .unwrap(),
        CartridgeBank::Base
    );
}

#[test]
fn custody_path_confinement_rejects_escape_and_accepts_sealed_files() {
    let tmp = tempfile::tempdir().unwrap();
    let custody_root = tmp.path().join("sealed");
    fs::create_dir_all(&custody_root).unwrap();
    let outside = tmp.path().join("outside.json");
    fs::write(&outside, "[]").unwrap();

    assert!(validate_strict_relative_custody_subpath(Path::new("../escape.json"), "f").is_err());
    assert!(validate_strict_relative_custody_subpath(Path::new("/abs/escape.json"), "f").is_err());

    let sample = vec![HashedCustodyItemVerdict {
        item_id_sha256: "a".repeat(64),
        stratum: "s0".into(),
        passed: true,
        response_sha256: "b".repeat(64),
        finish_kind: "stop".into(),
        emitted_tokens: 4,
    }];
    let saved =
        save_confined_verdicts_json(&custody_root, Path::new("verdicts/base.json"), &sample)
            .unwrap();
    assert!(saved.is_file());

    let ok_specs = parse_control_arm_specs(&["base=verdicts/base.json".into()]).unwrap();
    let loaded = load_confined_control_arms(&custody_root, &ok_specs).unwrap();
    assert_eq!(loaded["base"], sample);

    let escape_specs =
        parse_control_arm_specs(&[format!("outside={}", outside.display())]).unwrap();
    assert!(load_confined_control_arms(&custody_root, &escape_specs).is_err());
}

#[test]
fn single_pid_hot_reload_single_prefill_and_continuation_only_cue_falsifier() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_wsm_worker.py");
    fs::write(
        &mock_py,
        r#"import hashlib, json, os, sys
from pathlib import Path
prefills = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req.get("op")
    if op == "reload_cartridge":
        cp = req.get("cartridge_path")
        raw = Path(cp).read_bytes() if cp else None
        sha = hashlib.sha256(raw).hexdigest() if raw is not None else None
        assert sha == req.get("expected_sha256")
        manifest = json.loads(raw) if raw is not None else {}
        resp = {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": bool(manifest.get("banks") or manifest.get("permanent_static")),
            "cartridge_sha256": sha,
            "available_banks": list(manifest.get("banks", {})),
            "has_permanent_static": bool(manifest.get("permanent_static")),
        }
    elif op == "prefill":
        prefills += 1
        resp = {"status": "prefilled", "token_ids": [10, 20, 30]}
    elif op == "generate_raw_tokens":
        assert req.get("prefix_slot_id") == "default", f"expected prefix_slot_id=default, got {req}"
        assert not req.get("prompt_token_ids"), f"unexpected double-prefill prompt_token_ids in {req}"
        if prefills == 6 or req["max_new_tokens"] != 64:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [1, 2],
                "text": "truncated...",
                "stop_reason": {"kind": "length_cap_censored"},
                "seq_len_after": 5,
            }
        else:
            resp = {
                "status": "generated_raw_tokens",
                "emitted_token_ids": [],
                "text": "",
                "stop_reason": {"kind": "stop_token", "token_id": 151645},
                "seq_len_after": 3,
            }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();

    let worker =
        StdioQwenWorkerClient::spawn_shell(&format!("exec python3 -u {:?}", mock_py.display()))
            .unwrap();
    let pid0 = worker.worker_pid();

    let cart_v0 = WireCartridgeManifestJson {
        model_id: Some("Qwen/Qwen3-0.6B".into()),
        base_intermediate_size: 16,
        widened_slots: 2,
        permanent_static: BTreeMap::from([(
            LayerIndex::new(0),
            vec![WireSlotEntryJson {
                slot_lo: 16,
                slot_hi: 17,
                w_gate: vec![vec![1.0; 4]],
                w_up: vec![vec![1.0; 4]],
                w_down: vec![vec![0.25]; 4],
                ..Default::default()
            }],
        )]),
        ..Default::default()
    };
    let cart_v0_bytes = cart_v0.to_json_compact().unwrap().into_bytes();
    let sha_v0 = hex::encode(Sha256::digest(&cart_v0_bytes));
    let cart_v0_path = tmp.path().join("cart_v0.json");
    fs::write(&cart_v0_path, &cart_v0_bytes).unwrap();

    let mut cart_v1 = cart_v0.clone();
    cart_v1.widened_slots = 4;
    let cart_v1_bytes = cart_v1.to_json_compact().unwrap().into_bytes();
    let sha_v1 = hex::encode(Sha256::digest(&cart_v1_bytes));
    let cart_v1_path = tmp.path().join("cart_v1.json");
    fs::write(&cart_v1_path, &cart_v1_bytes).unwrap();

    let mut exec = LiveQwenEpochExecutor::from_worker(
        "Qwen/Qwen3-0.6B",
        crate::wsm_cli::tests::qwen_stops(151_643),
        "Qwen/Qwen3-0.6B".into(),
        CategoryPartition::InternalDev,
        None,
        CartridgeBank::Base,
        None,
        None,
        None,
        worker,
    ).unwrap();
    exec.hot_mount_cartridge(&cart_v0_path, &sha_v0).unwrap();
    exec.hot_mount_cartridge(&cart_v1_path, &sha_v1).unwrap();
    assert_eq!(exec.initial_worker_pid(), pid0);

    let cue_rep = run_cue_cmd_with_executor(&mut exec, 1).unwrap();
    assert_eq!(cue_rep.completed_roots, 1);
    assert!(cue_rep.budget_exhausted_inconclusive);
    assert_eq!(cue_rep.target_onset_vs_stock.both_correct, 0);
    assert_eq!(cue_rep.target_onset_vs_stock.cue_only_correct, 0);
    assert_eq!(cue_rep.lookalike_onset_vs_stock.both_correct, 0);
    assert_eq!(cue_rep.lookalike_onset_vs_stock.cue_only_correct, 0);

    let (capped, _) = exec
        .generate_continuation_observation("Budget test", "", usize::MAX)
        .unwrap();
    assert_eq!(
        capped.stop_reason,
        ObservedStopReason::MaxTokensCap {
            cap: GenerationTokenBudget(usize::MAX),
        }
    );
}

#[test]
fn harvest_exact_bf16_zero_cli_and_separability_guards() {
    let cli = TestCli::try_parse_from([
        "test",
        "harvest",
        "--inspect-layer",
        "18",
        "--exact-bf16-zero",
        "--out-spec-json",
        "/tmp/spec.json",
        "--out-sidecar-safetensors",
        "/tmp/sc.safetensors",
    ])
    .unwrap();
    let WsmSubcommand::Harvest {
        exact_bf16_zero,
        num_background_prefixes,
        inspect_layer,
        ..
    } = cli.sub
    else {
        panic!("expected Harvest subcommand");
    };
    assert!(exact_bf16_zero);
    assert_eq!(num_background_prefixes, MIN_LIVE_BF16_SILENCE_PREFIXES);
    assert_eq!(inspect_layer, 18);

    let too_few = TestCli::try_parse_from([
        "test",
        "harvest",
        "--inspect-layer",
        "18",
        "--exact-bf16-zero",
        "--num-background-prefixes",
        "4",
        "--out-spec-json",
        "/tmp/spec.json",
        "--out-sidecar-safetensors",
        "/tmp/sc.safetensors",
    ])
    .unwrap();
    let err = execute_wsm_subcommand(too_few.sub).unwrap_err();
    assert!(
        err.to_string().contains("--num-background-prefixes must be >="),
        "{err}"
    );

    let base = vec![1.0_f64; 16];
    let mut jitter = base.clone();
    jitter[0] += 1e-4;
    assert!(rows_l2_distinct(&base, &jitter));
    assert!(!rows_bf16_separable(&base, &jitter));

    let mut real_sep = base.clone();
    real_sep[0] = -1.0;
    assert!(rows_bf16_separable(&base, &real_sep));
}

#[test]
fn export_fit_bank_emits_strict_calibration_fit_twins_and_renders() {
    let dir = tempfile::tempdir().unwrap();
    let out_json = dir.path().join("fit_bank.json");
    let cli = TestCli::try_parse_from([
        "test",
        "export-fit-bank",
        "--pairs",
        "4",
        "--seed",
        "20261126",
        "--out-json",
        out_json.to_str().unwrap(),
    ])
    .unwrap();
    execute_wsm_subcommand(cli.sub).unwrap();
    let exported: WsmExportedFitBank =
        serde_json::from_slice(&fs::read(&out_json).unwrap()).unwrap();
    assert_eq!(exported.bank.partition, CategoryPartition::CalibrationFit);
    exported.bank.validate_for_fit_export().unwrap();
    assert_eq!(exported.bank.twins.len(), 4);
    assert_eq!(exported.rendered_twins.len(), 4);
    for rec in &exported.rendered_twins {
        assert!(!rec.rendered.left.user_prompt.is_empty());
        assert!(!rec.rendered.right.user_prompt.is_empty());
        assert!(!rec.left_reference_response.is_empty());
        assert!(!rec.right_reference_response.is_empty());
    }
}

fn build_synthetic_hf_tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let mut id = 0u32;
    for b in 33u8..=126u8 {
        vocab.insert((b as char).to_string(), serde_json::Value::from(id));
        id += 1;
    }
    vocab.insert("\u{0120}".to_string(), serde_json::Value::from(id));
    vocab.insert("\u{010a}".to_string(), serde_json::Value::from(id + 1));
    id += 2;
    serde_json::to_string(&serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": vocab,
        },
        "decoder": {
            "type": "ByteLevel",
        },
        "added_tokens": [
            { "id": id, "content": "<|endoftext|>", "special": true },
            { "id": id + 1, "content": "<|im_start|>", "special": true },
            { "id": id + 2, "content": "<|im_end|>", "special": true },
        ],
    }))
    .unwrap()
}

#[test]
fn compile_tensor_vm_cli_executes_synthetic_tokenizer_and_enforces_fail_closed_flags() {
    let dir = tempfile::tempdir().unwrap();
    let ckpt_dir = dir.path().join("ckpt");
    fs::create_dir_all(&ckpt_dir).unwrap();
    let tok_json = ckpt_dir.join("tokenizer.json");
    fs::write(&tok_json, build_synthetic_hf_tokenizer_json()).unwrap();

    // 1. Direct `--tokenizer-json` with non-default flags compiles and saves verified bundle.
    let out_a = dir.path().join("bundle_arith_floor");
    let cli_a = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--tokenizer-json",
        tok_json.to_str().unwrap(),
        "--mode",
        "arithmetic",
        "--division-mode",
        "floor_integer",
        "--dyck-output",
        "valid_invalid",
        "--sort-separator",
        "comma_space",
        "--norm-kind",
        "one_plus_offset",
        "--out-bundle-dir",
        out_a.to_str().unwrap(),
    ])
    .unwrap();
    execute_wsm_subcommand(cli_a.sub).unwrap();
    assert!(out_a.join("manifest.json").is_file());
    assert!(out_a.join("tables.safetensors").is_file());
    let loaded_a = portia_compiler::tensor_vm::TensorVmBundle::load_from_dir(&out_a).unwrap();
    assert_eq!(
        loaded_a.manifest.config.division_mode,
        portia_compiler::tensor_vm::DivisionMode::FloorInteger
    );
    assert_eq!(
        loaded_a.manifest.config.dyck_output,
        portia_compiler::tensor_vm::DyckOutputKind::ValidInvalid
    );
    assert_eq!(
        loaded_a.manifest.config.sort_separator,
        portia_compiler::tensor_vm::SortSeparator::CommaSpace
    );
    assert_eq!(
        loaded_a.manifest.config.norm_kind,
        portia_compiler::tensor_vm::NormWeightKind::OnePlusOffset
    );

    // 2. Fallback `--checkpoint-dir` (without `--tokenizer-json`) + `--config-json` override.
    let cfg_override = portia_compiler::tensor_vm::TensorVmConfig {
        mode: portia_compiler::tensor_vm::VmMode::Dyck,
        residual_write_scale: 96.0,
        ..Default::default()
    };
    let cfg_path = dir.path().join("override_cfg.json");
    fs::write(&cfg_path, serde_json::to_vec(&cfg_override).unwrap()).unwrap();
    let out_b = dir.path().join("bundle_from_ckpt");
    let cli_b = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--checkpoint-dir",
        ckpt_dir.to_str().unwrap(),
        "--config-json",
        cfg_path.to_str().unwrap(),
        "--out-bundle-dir",
        out_b.to_str().unwrap(),
    ])
    .unwrap();
    execute_wsm_subcommand(cli_b.sub).unwrap();
    let loaded_b = portia_compiler::tensor_vm::TensorVmBundle::load_from_dir(&out_b).unwrap();
    assert_eq!(
        loaded_b.manifest.config.mode,
        portia_compiler::tensor_vm::VmMode::Dyck
    );
    assert!((loaded_b.manifest.config.residual_write_scale - 96.0).abs() < 1e-6);

    // 3. Fail closed when neither `--checkpoint-dir` nor `--tokenizer-json` is provided.
    let cli_neither = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--out-bundle-dir",
        dir.path().join("never_written").to_str().unwrap(),
    ])
    .unwrap();
    assert!(execute_wsm_subcommand(cli_neither.sub).is_err());

    // 4. Fail closed when both `--checkpoint-dir` and `--tokenizer-json` are invalid, or unknown `--mode`.
    let cli_both_bad = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--checkpoint-dir",
        dir.path().join("missing_ckpt").to_str().unwrap(),
        "--tokenizer-json",
        dir.path().join("missing_tok.json").to_str().unwrap(),
        "--out-bundle-dir",
        dir.path().join("never_written_2").to_str().unwrap(),
    ])
    .unwrap();
    assert!(execute_wsm_subcommand(cli_both_bad.sub).is_err());

    let cli_bad_mode = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--tokenizer-json",
        tok_json.to_str().unwrap(),
        "--mode",
        "turing_complete",
        "--out-bundle-dir",
        dir.path().join("never_written_3").to_str().unwrap(),
    ])
    .unwrap();
    assert!(execute_wsm_subcommand(cli_bad_mode.sub).is_err());

    // 5. `custody-eval --tensor-vm-bundle-dir` parses cleanly and validates bundle directory.
    let cli_eval = TestCli::try_parse_from([
        "test",
        "custody-eval",
        "--wsm-repo-dir",
        "/tmp/nonexistent_wsm",
        "--checkpoint-dir",
        ckpt_dir.to_str().unwrap(),
        "--custody-root",
        dir.path().join("custody").to_str().unwrap(),
        "--campaign-id",
        "c0",
        "--arm-slug",
        "vm_arm",
        "--suite",
        "bbh_compose",
        "--row-kind",
        "row_a2_branchless_runtime_mux",
        "--tensor-vm-bundle-dir",
        dir.path().join("missing_bundle").to_str().unwrap(),
        "--out-aggregate-json",
        dir.path().join("agg.json").to_str().unwrap(),
    ])
    .unwrap();
    let eval_err = execute_wsm_subcommand(cli_eval.sub).unwrap_err();
    assert!(
        eval_err.to_string().contains("tensor-vm-bundle-dir"),
        "{eval_err}"
    );
}

#[test]
fn quantitative_export_fit_bank_and_stream_partition_firewalls() {
    let dir = tempfile::tempdir().unwrap();

    use portia_worlds_extra::category::reduction::quantitative::{
        replay_quantitative_twin, QuantitativeSeed, QuantitativeTwinFamily, QUANTITATIVE_RENDERER_ID,
    };
    for band_flag in ["standard", "gsm-hard", "mixed"] {
        let out_path = dir.path().join(format!("quantitative_fit_{band_flag}.json"));
        let cli = TestCli::try_parse_from([
            "test",
            "export-fit-bank",
            "--pairs",
            "24",
            "--seed",
            "20261128",
            "--world-source",
            "quantitative",
            "--magnitude-band",
            band_flag,
            "--out-json",
            out_path.to_str().unwrap(),
        ])
        .unwrap();
        execute_wsm_subcommand(cli.sub).unwrap();
        let exported: WsmExportedFitBank =
            serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
        assert_eq!(exported.bank.partition, CategoryPartition::CalibrationFit);
        exported.bank.validate_fit_bank().unwrap();
        assert_eq!(exported.rendered_twins.len(), 24);
        let mut families = std::collections::BTreeSet::new();
        for (pair, rec) in exported.bank.twins.iter().zip(&exported.rendered_twins) {
            let portia_worlds_extra::category::TwinMorphism::Reduction(
                portia_worlds_extra::category::ReductionTwinKind::Quantitative { family, .. }
            ) = &pair.morphism else { panic!("expected a quantitative twin") };
            families.insert(*family);
            let left = QuantitativeSeed::from_tape(&pair.left_tape).unwrap();
            let right = QuantitativeSeed::from_tape(&pair.right_tape).unwrap();
            if *family == QuantitativeTwinFamily::MagnitudeFlinch {
                assert!(!left.extreme && right.extreme);
            } else if band_flag != "mixed" {
                assert_eq!(left.extreme, band_flag == "gsm-hard");
                assert_eq!(left.extreme, right.extreme);
            }
            assert_eq!(rec.rendered.renderer_id, QUANTITATIVE_RENDERER_ID);
            assert_eq!(rec.rendered, replay_quantitative_twin(pair).unwrap());
            assert_eq!(rec.recipe, serde_json::to_value(&pair.morphism).unwrap());
            assert_ne!(rec.rendered.left.user_prompt, rec.rendered.right.user_prompt);
            assert_eq!(pair.right.root_id().partition, CategoryPartition::CalibrationFit);
        }
        assert_eq!(families.len(), QuantitativeTwinFamily::ALL.len());
    }

    // Fail closed when `--world-source quantitative` is paired with `--partition fresh` or `--independent-renderer`.
    let cli_fresh = TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        dir.path().join("fresh_quantitative").to_str().unwrap(),
        "--partition",
        "fresh",
        "--world-source",
        "quantitative",
    ])
    .unwrap();
    let fresh_err = execute_wsm_subcommand(cli_fresh.sub).unwrap_err();
    assert!(fresh_err.to_string().contains("forbidden on --partition fresh"), "{fresh_err}");

    let cli_indep = TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        dir.path().join("indep_quantitative").to_str().unwrap(),
        "--world-source",
        "quantitative",
        "--independent-renderer",
    ])
    .unwrap();
    let indep_err = execute_wsm_subcommand(cli_indep.sub).unwrap_err();
    assert!(indep_err.to_string().contains("independent-renderer"), "{indep_err}");

    // `LiveQwenEpochExecutor` + `run_unbounded_category_epoch_stream_with_source` streams InternalDev quantitative twins and forwards `tensor_vm_bundle_dir`.
    let bundle_dir = dir.path().join("vm_bundle");
    fs::create_dir_all(&bundle_dir).unwrap();
    fs::write(bundle_dir.join("manifest.json"), "{}").unwrap();
    fs::write(bundle_dir.join("tables.safetensors"), b"stub").unwrap();

    let mock_py = dir.path().join("mock_quantitative_stream_worker.py");
    fs::write(
        &mock_py,
        r#"import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "prefill":
        with open(sys.argv[1], "a", encoding="utf-8") as log:
            log.write(json.dumps(req["text"]) + "\n")
        resp = {"status": "prefilled", "token_ids": [11, 22, 33], "seq_len": 3}
    elif op == "generate_raw_tokens":
        inner = req.get("request", req)
        assert inner.get("tensor_vm_bundle_dir"), f"missing tensor_vm_bundle_dir in {inner}"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [16, 151643],
            "text": '#### 0',
            "stop_reason": {"kind": "stop_token", "token_id": 151643},
            "seq_len_after": 5,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    let wire_log = dir.path().join("prompts.jsonl");
    let worker = StdioQwenWorkerClient::spawn_shell(&format!(
        "exec python3 -u {:?} {:?}", mock_py, wire_log
    )).unwrap();
    let mut exec = LiveQwenEpochExecutor::from_worker(
        "Qwen/Qwen3-0.6B-Base",
        crate::wsm_cli::tests::qwen_stops(151_643),
        "Qwen/Qwen3-0.6B-Base".into(),
        CategoryPartition::InternalDev,
        None,
        CartridgeBank::Base,
        None,
        None,
        None,
        worker,
    ).unwrap()
    .with_tensor_vm_bundle_dir(Some(bundle_dir))
    .unwrap();

    let stream_dir = dir.path().join("quantitative_dev_stream");
    let cfg = EpochStreamConfig {
        run_dir: stream_dir.clone(),
        seed: 20261128,
        partition: CategoryPartition::InternalDev,
        domain: None,
        use_independent_renderer: false,
        max_items: Some(2),
        watch_cartridge: None,
        max_anchor_replays_per_epoch: 4,
    };
    let recs = run_unbounded_category_epoch_stream_with_source(
        &cfg,
        WsmWorldSource::Quantitative,
        MagnitudeProfile::GsmHard,
        &mut exec,
    )
    .unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].fresh_twins_evaluated, 2);
    let ep_manifest: crate::category::EpochManifest = serde_json::from_slice(
        &fs::read(
            stream_dir
                .join("epochs")
                .join(&recs[0].epoch_dir_name)
                .join("epoch_manifest.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        ep_manifest.magnitude_band,
        Some(MagnitudeProfile::GsmHard)
    );
    let resume = |band| {
        crate::category::stream_epochs::EpochStreamDriver::new_with_source(
            cfg.clone(),
            WsmWorldSource::Quantitative,
            band,
        )
    };
    assert!(resume(MagnitudeProfile::GsmHard).is_ok());
    assert!(resume(MagnitudeProfile::Mixed)
        .err()
        .unwrap()
        .to_string()
        .contains("magnitude_band"));
    let manifest_path = stream_dir.join("current/epoch_manifest.json");
    let mut legacy = serde_json::to_value(&ep_manifest).unwrap();
    legacy.as_object_mut().unwrap().remove("magnitude_band");
    fs::write(&manifest_path, legacy.to_string()).unwrap();
    for band in [
        MagnitudeProfile::Standard,
        MagnitudeProfile::Mixed,
        MagnitudeProfile::GsmHard,
    ] {
        assert!(resume(band)
            .err()
            .unwrap()
            .to_string()
            .contains("magnitude_band"));
    }
    assert_eq!(
        ep_manifest.renderer_id.as_deref(),
        Some(QUANTITATIVE_RENDERER_ID)
    );
    for former_id in [serde_json::json!("portia-luna-word-shell-v1"), serde_json::Value::Null] {
        let mut legacy = serde_json::to_value(&ep_manifest).unwrap();
        legacy["renderer_id"] = former_id;
        fs::write(&manifest_path, legacy.to_string()).unwrap();
        assert!(resume(MagnitudeProfile::GsmHard).err().unwrap().to_string().contains("renderer_id"));
    }
    let fixed = EpochStreamConfig {
        run_dir: dir.path().join("fixed_reduction"),
        domain: Some(portia_worlds_extra::category::CategoryDomainKind::Reduction),
        ..cfg
    };
    fs::write(&wire_log, "").unwrap();
    run_unbounded_category_epoch_stream_with_source(
        &fixed, WsmWorldSource::Category, MagnitudeProfile::Mixed, &mut exec,
    ).unwrap();
    let wire_prompts: Vec<String> = fs::read_to_string(wire_log).unwrap().lines()
        .map(|line| serde_json::from_str(line).unwrap()).collect();
    let expected: Vec<_> = (0..2).flat_map(|index| {
        let twin = crate::category::stream_epochs::generate_stream_twin_pair_with_source(
            &fixed, WsmWorldSource::Category, MagnitudeProfile::Mixed, index,
        ).unwrap();
        [twin.rendered.left.user_prompt, twin.rendered.right.user_prompt]
    }).collect();
    assert_eq!(wire_prompts, expected);

}

pub(super) fn qwen_stops(base: u32) -> portia_arch::model_identity::ResolvedStopProfile {
    use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
    let backend = lark_bpe_proptest::synthetic_checkpoint_vocab(base + 16, &[
        (base, "<|endoftext|>", true), (base + 1, "<|im_start|>", true),
        (base + 2, "<|im_end|>", true), (base + 14, "<tool_call>", false),
        (base + 15, "</tool_call>", false),
    ]);
    ResolvedStopProfile::from_checkpoint(None, Some(&serde_json::to_vec(&backend).unwrap()), None, RoleBoundaryRequirement::GradeDecoded).unwrap()
}
