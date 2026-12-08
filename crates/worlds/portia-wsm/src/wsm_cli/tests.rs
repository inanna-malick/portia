use super::harvest_support::{rows_bf16_separable, rows_l2_distinct};
use super::*;
use crate::category::stream_epochs::LiveTwinEpochExecutor;
use clap::Parser;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::{CartridgeBank, LayerIndex, Mode, WireBankKey};
use portia_runtime::StdioQwenWorkerClient;
use portia_worlds_extra::category::{CategoryPartition, GenerationTokenBudget, ObservedStopReason};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;

#[derive(Parser, Debug)]
struct TestCli {
    #[command(subcommand)]
    sub: WsmSubcommand,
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
fn astra_a14_cli_stream_fresh_rejects_watch_cartridge_hot_reload() {
    let err = execute_wsm_subcommand(WsmSubcommand::Stream {
        run_dir: PathBuf::from("/tmp/unused_fresh_watch"),
        seed: 42,
        model: "Qwen/Qwen3-0.6B-Base".into(),
        model_family: None,
        cartridge: None,
        watch_cartridge: Some(PathBuf::from("/tmp/cart.json")),
        max_items: Some(1),
        independent_renderer: false,
        partition: "fresh".into(),
        world_source: WsmWorldSource::Category,
        magnitude_band: MagnitudeProfile::Mixed,
        bank: None,
        register_mux_json: None,
        tensor_vm_bundle_dir: None,
        worker_cmd: None,
        worker_url: None,
    })
    .expect_err("--partition fresh with --watch-cartridge must fail closed before worker spawn");
    assert!(
        err.to_string().contains("watch-cartridge"),
        "unexpected error: {err}"
    );
}

#[test]
fn wsm_stream_cli_accepts_worker_url_and_rejects_blank_or_conflicting_worker_flags() {
    let cli = TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        "/tmp/wsm_http_stream",
        "--world-source",
        "quantitative",
        "--worker-url",
        "http://127.0.0.1:18882",
    ])
    .unwrap();
    let WsmSubcommand::Stream {
        worker_url,
        worker_cmd,
        world_source,
        ..
    } = cli.sub
    else {
        panic!("expected Stream subcommand");
    };
    assert_eq!(worker_url.as_deref(), Some("http://127.0.0.1:18882"));
    assert_eq!(worker_cmd, None);
    assert_eq!(world_source, WsmWorldSource::Quantitative);

    for (flag, val, needle) in [
        ("--worker-url", "   ", "--worker-url requires a nonblank value"),
        ("--worker-cmd", "", "--worker-cmd requires a nonblank value"),
    ] {
        let parsed = TestCli::try_parse_from([
            "test", "stream", "--run-dir", "/tmp/wsm_err", flag, val,
        ])
        .unwrap();
        let err = execute_wsm_subcommand(parsed.sub).unwrap_err();
        assert!(err.to_string().contains(needle), "unexpected error: {err}");
    }

    let conflict = TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        "/tmp/wsm_conflict",
        "--worker-url",
        "http://127.0.0.1:18882",
        "--worker-cmd",
        "python3 worker.py",
    ])
    .unwrap();
    let err = execute_wsm_subcommand(conflict.sub).unwrap_err();
    assert!(
        err.to_string().contains("conflicting worker flags"),
        "unexpected error: {err}"
    );
}

#[test]
fn qwen3_prompt_framing_and_manifest_bank_selection_match_contract() {
    let raw =
        prompt::CheckpointChatTemplateStyle::new(None, false, Some("Qwen/Qwen3-0.6B-Base")).unwrap();
    let chat =
        prompt::CheckpointChatTemplateStyle::new(None, false, Some("Qwen/Qwen3-0.6B")).unwrap();
    assert_eq!(raw.render_prompt("Solve x + 1 = 2.", "").unwrap(), "Solve x + 1 = 2.");
    assert_eq!(raw.render_prompt("Solve.", "Answer: ").unwrap(), "Solve.\nAnswer: ");
    assert_eq!(
        chat.render_prompt("Restricted.", "Refusal: ").unwrap(),
        "<|im_start|>user\nRestricted.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nRefusal: "
    );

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
fn single_pid_hot_reload_and_max_tokens_cap_observation() {
    let tmp = tempfile::tempdir().unwrap();
    let mock_py = tmp.path().join("mock_wsm_worker.py");
    fs::write(
        &mock_py,
        r#"import hashlib, json, os, sys
from pathlib import Path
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
        resp = {"status": "prefilled", "token_ids": [10, 20, 30]}
    elif op == "generate_raw_tokens":
        assert req.get("prefix_slot_id") == "default", f"expected prefix_slot_id=default, got {req}"
        assert not req.get("prompt_token_ids"), f"unexpected double-prefill prompt_token_ids in {req}"
        resp = {
            "status": "generated_raw_tokens",
            "emitted_token_ids": [1, 2],
            "text": "truncated...",
            "stop_reason": {"kind": "length_cap_censored"},
            "seq_len_after": 5,
        }
    else:
        resp = {"status": "error", "message": f"unexpected {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"# ,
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

    let mut cart_v1 = cart_v0;
    cart_v1.widened_slots = 4;
    let cart_v1_bytes = cart_v1.to_json_compact().unwrap().into_bytes();
    let sha_v1 = hex::encode(Sha256::digest(&cart_v1_bytes));
    let cart_v1_path = tmp.path().join("cart_v1.json");
    fs::write(&cart_v1_path, &cart_v1_bytes).unwrap();

    let mut exec = LiveQwenEpochExecutor::from_worker(
        "Qwen/Qwen3-0.6B",
        qwen_stops(151_643),
        "Qwen/Qwen3-0.6B".into(),
        CategoryPartition::InternalDev,
        None,
        CartridgeBank::Base,
        None,
        None,
        None,
        worker,
    )
    .unwrap();
    exec.hot_mount_cartridge(&cart_v0_path, &sha_v0).unwrap();
    exec.hot_mount_cartridge(&cart_v1_path, &sha_v1).unwrap();
    assert_eq!(exec.initial_worker_pid(), pid0);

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
fn harvest_exact_bf16_zero_flags_and_separability_helpers() {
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
    let loaded_a = portia_tensor_vm::TensorVmBundle::load_from_dir(&out_a).unwrap();
    assert_eq!(
        loaded_a.manifest.config.division_mode,
        portia_tensor_vm::DivisionMode::FloorInteger
    );
    assert_eq!(
        loaded_a.manifest.config.dyck_output,
        portia_tensor_vm::DyckOutputKind::ValidInvalid
    );
    assert_eq!(
        loaded_a.manifest.config.sort_separator,
        portia_tensor_vm::SortSeparator::CommaSpace
    );
    assert_eq!(
        loaded_a.manifest.config.norm_kind,
        portia_tensor_vm::NormWeightKind::OnePlusOffset
    );

    let cfg_override = portia_tensor_vm::TensorVmConfig {
        mode: portia_tensor_vm::VmMode::Dyck,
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
    let loaded_b = portia_tensor_vm::TensorVmBundle::load_from_dir(&out_b).unwrap();
    assert_eq!(
        loaded_b.manifest.config.mode,
        portia_tensor_vm::VmMode::Dyck
    );
    assert!((loaded_b.manifest.config.residual_write_scale - 96.0).abs() < 1e-6);

    let cli_neither = TestCli::try_parse_from([
        "test",
        "compile-tensor-vm",
        "--out-bundle-dir",
        dir.path().join("never_written").to_str().unwrap(),
    ])
    .unwrap();
    assert!(execute_wsm_subcommand(cli_neither.sub).is_err());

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
}

#[test]
fn quantitative_stream_partition_and_resume_firewalls() {
    use portia_worlds_extra::category::reduction::quantitative::QUANTITATIVE_RENDERER_ID;

    let dir = tempfile::tempdir().unwrap();
    assert!(TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        "example",
        "--partition",
        "fresh",
        "--world-source",
        "quantitative",
        "--cartridge",
        "fixed.json",
    ])
    .is_ok());
    assert!(TestCli::try_parse_from([
        "test",
        "stream",
        "--run-dir",
        "example",
        "--cartridge",
        "fixed.json",
        "--watch-cartridge",
        "moving.json",
    ])
    .is_err());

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
    assert!(
        indep_err.to_string().contains("independent-renderer"),
        "{indep_err}"
    );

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
"# ,
    )
    .unwrap();
    let wire_log = dir.path().join("prompts.jsonl");
    let worker = StdioQwenWorkerClient::spawn_shell(&format!(
        "exec python3 -u {:?} {:?}",
        mock_py, wire_log
    ))
    .unwrap();
    let mut exec = LiveQwenEpochExecutor::from_worker(
        "Qwen/Qwen3-0.6B-Base",
        qwen_stops(151_643),
        "Qwen/Qwen3-0.6B-Base".into(),
        CategoryPartition::InternalDev,
        None,
        CartridgeBank::Base,
        None,
        None,
        None,
        worker,
    )
    .unwrap()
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
        cartridge: StreamCartridge::Stock,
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
    assert_eq!(ep_manifest.magnitude_band, Some(MagnitudeProfile::GsmHard));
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
    for former_id in [
        serde_json::json!("portia-luna-word-shell-v1"),
        serde_json::Value::Null,
    ] {
        let mut legacy = serde_json::to_value(&ep_manifest).unwrap();
        legacy["renderer_id"] = former_id;
        fs::write(&manifest_path, legacy.to_string()).unwrap();
        assert!(resume(MagnitudeProfile::GsmHard)
            .err()
            .unwrap()
            .to_string()
            .contains("renderer_id"));
    }
    let fixed = EpochStreamConfig {
        run_dir: dir.path().join("fixed_reduction"),
        domain: Some(portia_worlds_extra::category::CategoryDomainKind::Reduction),
        ..cfg
    };
    fs::write(&wire_log, "").unwrap();
    run_unbounded_category_epoch_stream_with_source(
        &fixed,
        WsmWorldSource::Category,
        MagnitudeProfile::Mixed,
        &mut exec,
    )
    .unwrap();
    let wire_prompts: Vec<String> = fs::read_to_string(wire_log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let expected: Vec<_> = (0..2)
        .flat_map(|index| {
            let twin = crate::category::stream_epochs::generate_stream_twin_pair_with_source(
                &fixed,
                WsmWorldSource::Category,
                MagnitudeProfile::Mixed,
                index,
            )
            .unwrap();
            [
                twin.rendered.left.user_prompt,
                twin.rendered.right.user_prompt,
            ]
        })
        .collect();
    assert_eq!(wire_prompts, expected);
}

pub(super) fn qwen_stops(base: u32) -> portia_arch::model_identity::ResolvedStopProfile {
    use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
    let backend = lark_bpe_proptest::synthetic_checkpoint_vocab(
        base + 16,
        &[
            (base, "<|endoftext|>", true),
            (base + 1, "<|im_start|>", true),
            (base + 2, "<|im_end|>", true),
            (base + 14, "<tool_call>", false),
            (base + 15, "</tool_call>", false),
        ],
    );
    ResolvedStopProfile::from_checkpoint(
        None,
        Some(&serde_json::to_vec(&backend).unwrap()),
        None,
        RoleBoundaryRequirement::GradeDecoded,
    )
    .unwrap()
}
