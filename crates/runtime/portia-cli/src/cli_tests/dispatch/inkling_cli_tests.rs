use super::*;
use clap::Parser;
use half::bf16;
use portia_compiler::inkling::{DiodeTargets, FullStackSiteDisposition};
use portia_compiler::wire::{WireSiteCartridgeManifestJson, WireVocabChannelPatchJson};
use portia_core::coords::{LoopSiteCoord, VisitIndex};
use portia_core::exo::{ExoChannel, ExoRoleEnvelope, INKLING_UNPADDED_VOCAB_SIZE};
use portia_core::{CartridgeBank, LayerIndex};
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use safetensors_surgeon::inkling::{
    project_modula_embed_row, project_modula_unembed_row, InklingDormantAlcoveSpec,
    VerifiedQuietAlcove,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;

fn encode_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_mini_inkling_checkpoint_and_tokenizer(dir: &Path, d: usize, moe_inter: usize, base_e: usize, vocab_rows: usize) {
    std::fs::create_dir_all(dir).expect("mkdir");

    // 1. Write `config.json`
    let cfg = json!({
        "model_type": "inkling2_loop",
        "hidden_size": d,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": 24,
        "n_routed_experts": base_e,
        "num_experts_per_tok": 8,
        "unpadded_vocab_size": INKLING_UNPADDED_VOCAB_SIZE,
    });
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("cfg json"),
    )
    .expect("write config.json");

    // 2. Write synthetic Inkling `tokenizer.json` + `tokenizer_config.json` + `processor_config.json`
    let mut added_tokens = Vec::new();
    let mut decoder = serde_json::Map::new();
    let mut additional = Vec::new();
    let mut vocab = serde_json::Map::new();
    vocab.insert("alpha".into(), json!(0));
    vocab.insert("beta".into(), json!(1));

    let fixed_names = BTreeMap::from([
        (199_998usize, "<|unused|>"),
        (199_999, "<|endoftext|>"),
        (200_000, "<|message_user|>"),
        (200_001, "<|message_model|>"),
        (200_003, "<|message_tool|>"),
        (200_049, "<|content_invoke_tool_json|>"),
        (200_057, "<|content_invoke_tool_text|>"),
    ]);
    for tid in 199_998..INKLING_UNPADDED_VOCAB_SIZE {
        let content = fixed_names
            .get(&tid)
            .copied()
            .map(str::to_owned)
            .unwrap_or_else(|| format!("<|unused_{tid}|>"));
        added_tokens.push(json!({
            "id": tid,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
        decoder.insert(
            tid.to_string(),
            json!({
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }),
        );
        additional.push(json!(content));
    }

    let tok_json = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    });
    let tok_cfg = json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "vocab_size": INKLING_UNPADDED_VOCAB_SIZE,
        "added_tokens_decoder": decoder,
        "additional_special_tokens": additional
    });
    let proc_cfg = json!({
        "processor_class": "Inkling2Processor",
        "image_token": "<|unused_200054|>"
    });
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&tok_json).expect("tok json"),
    )
    .expect("write tokenizer.json");
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tok_cfg).expect("tok_cfg json"),
    )
    .expect("write tokenizer_config.json");
    std::fs::write(
        dir.join("processor_config.json"),
        serde_json::to_vec_pretty(&proc_cfg).expect("proc_cfg json"),
    )
    .expect("write processor_config.json");

    // 3. Write single-file `model.safetensors` with untied vocab + `layers.23` 3D BF16 MoE
    let embed_bytes = encode_bf16_bytes(&vec![0.1f32; vocab_rows * d]);
    let unembed_bytes = encode_bf16_bytes(&vec![0.05f32; vocab_rows * d]);
    let rw_bytes = encode_bf16_bytes(&vec![0.01f32; base_e * d]);
    let mut base_rb = vec![-0.02f32; base_e];
    base_rb[4] = -0.45; // quiet alcove `L23.e4`
    let rb_bytes = encode_f32_bytes(&base_rb);
    let gu_bytes = encode_bf16_bytes(&vec![0.01f32; base_e * 2 * moe_inter * d]);
    let dn_bytes = encode_bf16_bytes(&vec![0.01f32; base_e * d * moe_inter]);

    let tensors = vec![
        (
            "model.llm.embed.weight",
            TensorView::new(Dtype::BF16, vec![vocab_rows, d], &embed_bytes).expect("tv"),
        ),
        (
            "model.llm.unembed.weight",
            TensorView::new(Dtype::BF16, vec![vocab_rows, d], &unembed_bytes).expect("tv"),
        ),
        (
            "model.llm.layers.23.mlp.gate.weight",
            TensorView::new(Dtype::BF16, vec![base_e, d], &rw_bytes).expect("tv"),
        ),
        (
            "model.llm.layers.23.mlp.gate.bias",
            TensorView::new(Dtype::F32, vec![base_e], &rb_bytes).expect("tv"),
        ),
        (
            "model.llm.layers.23.mlp.experts.w13_weight",
            TensorView::new(Dtype::BF16, vec![base_e, 2 * moe_inter, d], &gu_bytes).expect("tv"),
        ),
        (
            "model.llm.layers.23.mlp.experts.w2_weight",
            TensorView::new(Dtype::BF16, vec![base_e, d, moe_inter], &dn_bytes).expect("tv"),
        ),
    ];
    let st_bytes = safetensors::serialize(tensors, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), st_bytes).expect("write model.safetensors");
}

#[test]
fn inkling_cli_subcommands_verify_isa_patch_tokenizer_compile_manifest_and_patch_alcoves_roundtrip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_in = tmp.path().join("ckpt_in");
    let tok_out = tmp.path().join("tok_out");
    let alcove_out = tmp.path().join("alcove_out");
    let d = 32usize;
    let moe_inter = 32usize;
    let base_e = 16usize;
    let vocab_rows = 64usize;
    write_mini_inkling_checkpoint_and_tokenizer(&ckpt_in, d, moe_inter, base_e, vocab_rows);

    // 1. `portia-cli inkling verify-isa`
    let cli_verify = Cli::try_parse_from(["portia-cli", "inkling", "verify-isa"]).expect("parse verify-isa");
    match cli_verify.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("verify-isa ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }

    // 2. `portia-cli inkling patch-tokenizer` (default 14-token Exo ISA rewrite + idempotency + 200_054 guard)
    let cli_tok = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "patch-tokenizer",
        "--input-dir",
        ckpt_in.to_str().expect("utf8"),
        "--output-dir",
        tok_out.to_str().expect("utf8"),
    ])
    .expect("parse patch-tokenizer");
    match cli_tok.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("patch-tokenizer ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    let patched_tok_raw = std::fs::read_to_string(tok_out.join("tokenizer.json")).expect("read patched tok");
    assert!(patched_tok_raw.contains(ExoChannel::Edit.token_str()));
    assert!(patched_tok_raw.contains(ExoRoleEnvelope::Parent.token_str()));
    assert!(
        patched_tok_raw.contains("<|unused_200054|>"),
        "reserved image_token 200_054 must remain untouched!"
    );

    // 3. `portia-cli inkling compile-manifest`
    let mut raw_e = vec![0.25f32; d];
    raw_e[0] = 1.0;
    let mut raw_u = vec![0.10f32; d];
    raw_u[1] = 1.0;
    let modula_e = project_modula_embed_row(&raw_e, "embed.weight", 12).expect("proj e");
    let modula_u = project_modula_unembed_row(&raw_u, "unembed.weight", 12).expect("proj u");
    let vocab_patch = WireVocabChannelPatchJson {
        label: "exo_channel:Edit".to_string(),
        token_id: 12,
        token_str: ExoChannel::Edit.token_str().to_string(),
        donor_token_id: 4,
        embed_row: modula_e.clone(),
        unembed_row: Some(modula_u.clone()),
    };

    let make_row = |dir_idx: usize, scale: f64, seed: usize| -> Vec<f64> {
        (0..d)
            .map(|c| {
                let jitter = (((seed * 7 + c * 3) % 11) as f64 - 5.0) * 0.02;
                if c == dir_idx {
                    scale + jitter
                } else {
                    jitter
                }
            })
            .collect()
    };
    let x_pos_rows: Vec<Vec<f64>> = (0..6).map(|r| make_row(2, 2.5, r + 1)).collect();
    let x_neg_rows: Vec<Vec<f64>> = (0..6).map(|r| make_row(2, -2.5, r + 20)).collect();
    let x_bg_rows: Vec<Vec<f64>> = (0..8).map(|r| make_row(5, 1.8, r + 40)).collect();
    let mut w_down = vec![0.0f64; d];
    w_down[3] = 1.0;

    let manifest_spec = InklingFullStackManifestSpec {
        model_id: "thinkingmachines/Inkling-2-Mini".to_string(),
        hidden_size: d,
        moe_intermediate_size: moe_inter,
        obligations: vec![InklingManifestObligationSpec {
            obligation_id: "exo_payload_edit_l23".to_string(),
            bank: CartridgeBank::ExoPayload(ExoChannel::Edit),
            site: LoopSiteCoord::new(LayerIndex::new(23), VisitIndex::new(0)),
            disposition: FullStackSiteDisposition::Coda,
            diode: DiodeTargets::default(),
            x_pos_rows,
            x_neg_rows,
            x_bg_rows,
            x_pos_other_passes_rows: None,
            pos_group_ids: Some(vec![0, 0, 1, 1, 2, 2]),
            neg_group_ids: Some(vec![0, 0, 1, 1, 2, 2]),
            bg_group_ids: Some(vec![0, 0, 1, 1, 2, 2, 0, 1]),
            pair_midpoints_rows: None,
            readout_w_down: w_down,
            dynamic_outlier_k: None,
            post_conv_calibrated: true,
        }],
        vocab_patches: vec![vocab_patch.clone()],
        routers_by_layer: BTreeMap::new(),
    };
    let manifest_spec_path = tmp.path().join("manifest_spec.json");
    let manifest_out_path = tmp.path().join("compiled_inkling_manifest.json");
    std::fs::write(
        &manifest_spec_path,
        serde_json::to_vec_pretty(&manifest_spec).expect("spec json"),
    )
    .expect("write manifest_spec.json");

    // [witness M-2]: omitting `--allow-unverified-gate1` on a synthetic `--spec-json` fixture
    // whose conformal Gate-1 CV is not certified (`n_bg = 8 -> 1/9 > 0.005`) MUST fail closed:
    if let Commands::Inkling { action } = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "compile-manifest",
        "--spec-json",
        manifest_spec_path.to_str().expect("utf8"),
        "--out-json",
        manifest_out_path.to_str().expect("utf8"),
    ])
    .expect("parse compile-manifest without allow-unverified-gate1")
    .command
    {
        let gate1_err = inkling_subcommand(action)
            .expect_err("synthetic --spec-json without certified Gate-1 CV must fail closed");
        let msg = format!("{gate1_err:#}");
        assert!(
            msg.contains("Gate-1") && msg.contains("allow-unverified-gate1"),
            "expected Gate-1 fail-closed guidance on --spec-json, got: {msg}"
        );
    }
    assert!(
        !manifest_out_path.exists(),
        "failing closed at Gate-1 must not write partial output manifest"
    );

    // [control M-2]: passing `--allow-unverified-gate1` permits compiling the synthetic smoke spec:
    let cli_compile = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "compile-manifest",
        "--spec-json",
        manifest_spec_path.to_str().expect("utf8"),
        "--allow-unverified-gate1",
        "--out-json",
        manifest_out_path.to_str().expect("utf8"),
    ])
    .expect("parse compile-manifest");
    match cli_compile.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("compile-manifest ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }

    let loaded_manifest = WireSiteCartridgeManifestJson::from_json_str(
        &std::fs::read_to_string(&manifest_out_path).expect("read manifest"),
    )
    .expect("parse WireSiteCartridgeManifestJson");
    loaded_manifest
        .verify_schema_integrity()
        .expect("manifest schema integrity");
    assert_eq!(loaded_manifest.vocab_patches.len(), 1);
    assert!(loaded_manifest.widened_slots >= 1);

    // 4. `portia-cli inkling patch-alcoves --patch-exo-tokenizer` (`tensor_byte_delta == 0`!)
    let alcove_spec = InklingAlcoveCliSpec {
        hidden_size: None, // auto-read from checkpoint config.json!
        expected_moe_intermediate_size: Some(moe_inter),
        alcoves: vec![InklingDormantAlcoveSpec::single_slot(
            VerifiedQuietAlcove::L23QuartetPremiseTapper4.layer_index(),
            VerifiedQuietAlcove::L23QuartetPremiseTapper4.expert_index(),
            vec![0.05f32; d],
            -0.12f32, // inside (-1.0, b_(8) - 0.005 = -0.025)
            vec![0.2f32; d],
            vec![0.3f32; d],
            vec![0.1f32; d],
        )],
        vocab_patches: vec![vocab_patch],
        router_bias_gate: None,
    };
    let alcove_spec_path = tmp.path().join("alcove_spec.json");
    std::fs::write(
        &alcove_spec_path,
        serde_json::to_vec_pretty(&alcove_spec).expect("alcove spec json"),
    )
    .expect("write alcove_spec.json");

    let alcove_receipt = run_inkling_patch_alcoves(
        &ckpt_in,
        &alcove_spec_path,
        &alcove_out,
        true,
        true,
    )
    .expect("run_inkling_patch_alcoves");
    assert_eq!(
        alcove_receipt.patch.tensor_byte_delta, 0,
        "in-place native alcove surgery MUST be strictly zero-widening (tensor_byte_delta == 0)"
    );
    assert!(alcove_receipt.patch.tensors_modified >= 5);
    assert_eq!(
        alcove_receipt.tokenizer.rewritten_tokens().map(BTreeMap::len),
        Some(14)
    );
    let out_tok_txt =
        std::fs::read_to_string(alcove_out.join("tokenizer.json")).expect("read out tok");
    assert!(out_tok_txt.contains(ExoChannel::Fork.token_str()));
}

#[test]
fn inkling_cli_skeleton_extract_simulate_and_python_lab_bridge_roundtrip() {
    use portia_compiler::inkling::{
        compute_coda_l23_readout_target, CodaReadoutOptions, HydratedInklingSkeleton,
        SkeletonSiteAuditSpec, SkeletonSurgerySpec,
    };
    use portia_compiler::numerics::StateMatrix;
    use portia_core::exo::{
        CaptureSpecItem, CaptureSpecManifest, ExoAnchorKind, HippocraticPreflightReport,
        ParquetSafetensorsBundlePaths, PatchEvalArmSpec, PatchEvalArmWeights, PatchEvalPromptItem,
        PatchEvalSpecManifest, PatchEvalTargetSpec, TmlReasoningEffort,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = tmp.path().join("full24_ckpt");

    // Materialize a genuine 24-layer D=64 miniature Inkling2Loop checkpoint via `inkling_worker.self_test`
    // so both Rust pure-mmap `extract-skeleton` / `simulate-skeleton` and Python `lab-capture` /
    // `lab-eval-patch` / `hippocratic-preflight` execute against a real HuggingFace checkpoint!
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors().nth(3)
        .expect("repo root");
    let scripts_dir = repo_root.join("scripts");
    let py_bin = portia_compiler::model_identity::resolve_default_worker_python(Some(
        &scripts_dir.join("portia_inkling_stdio_worker.py"),
    ));
    let init_status = std::process::Command::new(&py_bin)
        .arg("-c")
        .arg(format!(
            "from pathlib import Path; from inkling_worker.self_test import save_miniature_inkling_checkpoint; save_miniature_inkling_checkpoint(Path({:?}))",
            ckpt_dir.display().to_string()
        ))
        .env("PYTHONPATH", &scripts_dir)
        .env("OMP_NUM_THREADS", "1")
        .status()
        .expect("spawn mini ckpt builder");
    assert!(init_status.success(), "save_miniature_inkling_checkpoint failed");

    // 1. `portia-cli inkling extract-skeleton`
    let skel_out = tmp.path().join("inkling_skeleton.safetensors");
    let cli_ext = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "extract-skeleton",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--out-safetensors",
        skel_out.to_str().expect("utf8"),
    ])
    .expect("parse extract-skeleton");
    match cli_ext.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("extract-skeleton ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    assert!(skel_out.is_file());

    // 2. `portia-cli inkling simulate-skeleton` (`< 0.2s` CPU nullspace + ShortConv + TopKRouter check)
    let hydrated = HydratedInklingSkeleton::from_safetensors_path(&skel_out).expect("hydrate skel");
    let d = hydrated.config.hidden_size;
    let v4: Vec<f64> = (0..d).map(|i| 0.2 + 0.01 * (i as f64)).collect();
    let h_fin: Vec<f64> = (0..d).map(|i| -0.1 + 0.02 * (i as f64)).collect();
    let mut u_pos = vec![0.0_f64; d];
    u_pos[3] = 1.0;
    let mut u_neg_row = vec![0.0_f64; d];
    u_neg_row[5] = 1.0;
    let u_negs = StateMatrix::try_new("u_negs", 1, d, u_neg_row).expect("u_negs");
    let readout = compute_coda_l23_readout_target(
        &v4,
        &h_fin,
        0.5,
        &hydrated.final_norm_weight,
        &u_pos,
        &u_negs,
        0.2,
        &[-0.1],
        &hydrated.post_mlp_sconv[&23],
        Some(&hydrated.reader_query_bank.final_input_query),
        &CodaReadoutOptions::default(),
    )
    .expect("coda l23 readout");

    let mut r_row = vec![0.0_f64; d];
    r_row[7] = 1.0;
    let sim_spec = SkeletonSurgerySpec {
        sites: vec![SkeletonSiteAuditSpec {
            label: "L23.e4_cli_test".into(),
            site: LoopSiteCoord::new(LayerIndex::new(23), VisitIndex::new(0)),
            replaced_expert_index: Some(4),
            router_row: Some(r_row.clone()),
            router_bias: Some(-0.15),
            w_gate: r_row.clone(),
            w_up: r_row,
            w_down: readout.w_down,
            post_conv_calibrated: false,
            include_cross_loop_messages: false,
            x_pos_rows: None,
            x_bg_rows: None,
        }],
        nullspace_tol: 1e-12,
        eps_bg: 0.005,
        top_k_override: None,
    };
    let sim_spec_path = tmp.path().join("sim_spec.json");
    let sim_report_path = tmp.path().join("sim_report.json");
    std::fs::write(
        &sim_spec_path,
        serde_json::to_vec_pretty(&sim_spec).expect("sim_spec json"),
    )
    .expect("write sim_spec");

    let cli_sim = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "simulate-skeleton",
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--spec-json",
        sim_spec_path.to_str().expect("utf8"),
        "--out-json",
        sim_report_path.to_str().expect("utf8"),
    ])
    .expect("parse simulate-skeleton");
    match cli_sim.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("simulate-skeleton ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    assert!(sim_report_path.is_file());

    // 3. `portia-cli inkling lab-capture` (with labeled pass/fail sibling items for bundle compilation!)
    let cap_bundle_dir = tmp.path().join("cli_lab_capture_bundle");
    let cap_manifest = CaptureSpecManifest {
        items: vec![
            CaptureSpecItem {
                item_id: "cli_cap_pass".into(),
                habitat: "Rust".into(),
                prompt_wire: Some("Implement FixedRing cleanly.".into()),
                anchor_kinds: vec![ExoAnchorKind::TurnOpenThink, ExoAnchorKind::CotEndHandoff],
                rollout_max_tokens: Some(4),
                effort: TmlReasoningEffort::HIGH,
                h0_pass: Some(true),
                ..CaptureSpecItem::default()
            },
            CaptureSpecItem {
                item_id: "cli_cap_fail".into(),
                parent_item_id: Some("cli_cap_pass".into()),
                habitat: "Rust".into(),
                prompt_wire: Some("Implement broken ring buffer.".into()),
                anchor_kinds: vec![ExoAnchorKind::TurnOpenThink, ExoAnchorKind::CotEndHandoff],
                rollout_max_tokens: Some(4),
                effort: TmlReasoningEffort::HIGH,
                h0_pass: Some(false),
                ..CaptureSpecItem::default()
            },
        ],
        anchor_kinds: Vec::new(),
        out_dir: cap_bundle_dir.clone(),
        site_steps: Vec::new(),
        seed: Some(19),
    };
    let cap_spec_path = tmp.path().join("cap_manifest.json");
    std::fs::write(
        &cap_spec_path,
        serde_json::to_vec_pretty(&cap_manifest).expect("cap json"),
    )
    .expect("write cap_manifest");

    let cli_cap = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-capture",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--spec-json",
        cap_spec_path.to_str().expect("utf8"),
    ])
    .expect("parse lab-capture");
    match cli_cap.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("lab-capture ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    let cap_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(&cap_bundle_dir);
    assert!(cap_paths.anchors_parquet.is_file());
    assert!(cap_paths.states_safetensors.is_file());

    // 4. `portia-cli inkling compile-manifest` directly from the `lab-capture` bundle directory + skeleton!
    // [witness M-2]: omitting `--allow-unverified-gate1` on the 2-item smoke bundle fails closed at Gate-1:
    let bundle_compiled_manifest_path = tmp.path().join("bundle_compiled_manifest.json");
    if let Commands::Inkling { action } = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "compile-manifest",
        "--bundle-dir",
        cap_bundle_dir.to_str().expect("utf8"),
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--target-bank",
        "ExoPayload:edit",
        "--target-visit-step",
        "47",
        "--out-json",
        bundle_compiled_manifest_path.to_str().expect("utf8"),
    ])
    .expect("parse compile-manifest without allow-unverified-gate1")
    .command
    {
        let gate1_err = inkling_subcommand(action)
            .expect_err("2-item smoke bundle without >=2 disjoint repos per split must fail Gate-1");
        let msg = format!("{gate1_err:#}");
        assert!(
            msg.contains("Gate-1") || msg.contains("allow-unverified-gate1"),
            "expected Gate-1 fail-closed guidance, got: {msg}"
        );
    }
    assert!(!bundle_compiled_manifest_path.exists());

    // [control M-2]: explicit `--allow-unverified-gate1` smoke flag permits compiling the 2-item fixture:
    let cli_bundle_compile = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "compile-manifest",
        "--bundle-dir",
        cap_bundle_dir.to_str().expect("utf8"),
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--target-bank",
        "ExoPayload:edit",
        "--target-visit-step",
        "47",
        "--allow-unverified-gate1",
        "--out-json",
        bundle_compiled_manifest_path.to_str().expect("utf8"),
    ])
    .expect("parse compile-manifest from bundle-dir");
    match cli_bundle_compile.command {
        Commands::Inkling { action } => {
            inkling_subcommand(action).expect("compile-manifest from bundle-dir ok")
        }
        other => panic!("expected Inkling, got {other:?}"),
    }
    assert!(bundle_compiled_manifest_path.is_file());

    // 4b. Fail-closed check: a capture bundle lacking `h0_pass == false` negative contrast MUST error
    //     instead of fabricating `anchors[..mid]` or `[+1.0, -0.5, ...]`:
    let no_contrast_dir = tmp.path().join("cli_no_contrast_bundle");
    let no_contrast_spec = CaptureSpecManifest {
        items: vec![CaptureSpecItem {
            item_id: "only_pass".into(),
            habitat: "Rust".into(),
            prompt_wire: Some("Implement FixedRing cleanly.".into()),
            anchor_kinds: vec![ExoAnchorKind::TurnOpenThink, ExoAnchorKind::CotEndHandoff],
            rollout_max_tokens: Some(4),
            effort: TmlReasoningEffort::HIGH,
            h0_pass: Some(true),
            ..CaptureSpecItem::default()
        }],
        anchor_kinds: Vec::new(),
        out_dir: no_contrast_dir.clone(),
        site_steps: Vec::new(),
        seed: Some(19),
    };
    let no_contrast_spec_path = tmp.path().join("no_contrast_cap.json");
    std::fs::write(
        &no_contrast_spec_path,
        serde_json::to_vec_pretty(&no_contrast_spec).expect("json"),
    )
    .expect("write");
    if let Commands::Inkling { action } = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-capture",
        "--checkpoint-dir",
        ckpt_dir.to_str().unwrap(),
        "--spec-json",
        no_contrast_spec_path.to_str().unwrap(),
    ])
    .unwrap()
    .command
    {
        inkling_subcommand(action).expect("lab-capture single-class ok");
    }
    if let Commands::Inkling { action } = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "compile-manifest",
        "--bundle-dir",
        no_contrast_dir.to_str().unwrap(),
        "--skeleton-safetensors",
        skel_out.to_str().unwrap(),
        "--target-bank",
        "ExoPayload:edit",
        "--target-visit-step",
        "47",
        "--out-json",
        tmp.path().join("should_not_exist.json").to_str().unwrap(),
    ])
    .unwrap()
    .command
    {
        let err = inkling_subcommand(action)
            .expect_err("bundle without positive/negative contrast must fail closed");
        assert!(
            err.to_string().contains("contrast"),
            "expected explicit contrast error, got: {err}"
        );
    }

    // 5. `portia-cli inkling simulate-skeleton` directly against the bundle-compiled `WireSiteCartridgeManifestJson`!
    let bundle_sim_report_path = tmp.path().join("bundle_sim_report.json");
    let cli_bundle_sim = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "simulate-skeleton",
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--spec-json",
        bundle_compiled_manifest_path.to_str().expect("utf8"),
        "--out-json",
        bundle_sim_report_path.to_str().expect("utf8"),
    ])
    .expect("parse simulate-skeleton on bundle manifest");
    match cli_bundle_sim.command {
        Commands::Inkling { action } => {
            inkling_subcommand(action).expect("simulate-skeleton on bundle manifest ok")
        }
        other => panic!("expected Inkling, got {other:?}"),
    }

    // 6. `portia-cli inkling hippocratic-preflight --cartridge-json` + `portia-cli inkling lab-eval-patch`
    let eval_bundle_dir = tmp.path().join("cli_eval_bundle");
    let mut arms = BTreeMap::new();
    arms.insert(
        "stock".to_string(),
        PatchEvalArmSpec {
            wire_profile: None,
            weights: PatchEvalArmWeights::UnpatchedStock,
            description: Some("stock arm".into()),
        },
    );
    arms.insert(
        "exomonad".to_string(),
        PatchEvalArmSpec {
            wire_profile: None,
            weights: PatchEvalArmWeights::CartridgeManifest {
                manifest_path: bundle_compiled_manifest_path.clone(),
            },
            description: Some("bundle-compiled cartridge arm".into()),
        },
    );
    let eval_manifest = PatchEvalSpecManifest {
        arms: arms.clone(),
        tasks_or_prompts: PatchEvalTargetSpec::Prompts {
            prompts: vec![PatchEvalPromptItem {
                item_id: "cli_p1".into(),
                habitat: "Python".into(),
                prompt_wire: "Write merge_sorted_intervals.".into(),
                max_new_tokens: Some(4),
                ..PatchEvalPromptItem::default()
            }],
        },
        seed: 23,
        out_dir: Some(eval_bundle_dir.clone()),
        anchor_kinds: vec![ExoAnchorKind::TurnOpenThink],
        site_steps: Vec::new(),
    };
    let eval_spec_path = tmp.path().join("eval_manifest.json");
    std::fs::write(
        &eval_spec_path,
        serde_json::to_vec_pretty(&eval_manifest).expect("eval json"),
    )
    .expect("write eval_manifest");

    let cli_eval = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-eval-patch",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--spec-json",
        eval_spec_path.to_str().expect("utf8"),
    ])
    .expect("parse lab-eval-patch");
    match cli_eval.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("lab-eval-patch ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    assert!(eval_bundle_dir.join("states.safetensors").is_file());

    // Verify `PatchEvalTargetSpec::GymTasks` is cleanly rejected in standalone `lab-eval-patch` pointing to `portia-lab gym`:
    let gym_spec = PatchEvalSpecManifest {
        arms,
        tasks_or_prompts: PatchEvalTargetSpec::GymTasks {
            task_ids: vec!["canary-1".into()],
            max_turns: Some(4),
        },
        seed: 23,
        out_dir: None,
        anchor_kinds: Vec::new(),
        site_steps: Vec::new(),
    };
    let gym_spec_path = tmp.path().join("gym_eval_manifest.json");
    std::fs::write(
        &gym_spec_path,
        serde_json::to_vec_pretty(&gym_spec).expect("gym json"),
    )
    .expect("write gym_eval_manifest");
    let cli_gym = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-eval-patch",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--spec-json",
        gym_spec_path.to_str().expect("utf8"),
    ])
    .expect("parse gym lab-eval-patch");
    match cli_gym.command {
        Commands::Inkling { action } => {
            let err = inkling_subcommand(action).expect_err("GymTasks must be rejected");
            assert!(
                err.to_string().contains("portia-lab gym"),
                "expected clear pointer to `portia-lab gym`, got: {err}"
            );
        }
        other => panic!("expected Inkling, got {other:?}"),
    }

    let hip_json_path = tmp.path().join("hip_report.json");
    let cli_hip = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "hippocratic-preflight",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--cartridge-json",
        bundle_compiled_manifest_path.to_str().expect("utf8"),
        "--prompts-per-habitat",
        "1",
        "--max-new-tokens",
        "3",
        "--out-json",
        hip_json_path.to_str().expect("utf8"),
    ])
    .expect("parse hippocratic-preflight");
    match cli_hip.command {
        Commands::Inkling { action } => {
            inkling_subcommand(action).expect("hippocratic-preflight ok")
        }
        other => panic!("expected Inkling, got {other:?}"),
    }
    let parsed_hip: HippocraticPreflightReport = serde_json::from_str(
        &std::fs::read_to_string(&hip_json_path).expect("read hip_report.json"),
    )
    .expect("deserialize HippocraticPreflightReport");
    assert!(parsed_hip.passed);
    assert!(parsed_hip.deepswe_firewall_clean);
    assert_eq!(parsed_hip.habitats.len(), 10);

    // 7. Verify `build_local_lab_capture_py_args` forwards `--cartridge-json` when present:
    let args_no_cart = crate::cli_commands::build_local_lab_capture_py_args(
        &ckpt_dir,
        &cap_spec_path,
        &cap_bundle_dir,
        portia_core::exo::D1ExperimentArm::Stock,
        "r0",
        None,
    );
    assert!(!args_no_cart.iter().any(|a| a == "--cartridge-json"));
    let args_with_cart = crate::cli_commands::build_local_lab_capture_py_args(
        &ckpt_dir,
        &cap_spec_path,
        &cap_bundle_dir,
        portia_core::exo::D1ExperimentArm::ExoMonad,
        "r1",
        Some(&bundle_compiled_manifest_path),
    );
    assert!(args_with_cart.windows(2).any(|w| {
        w[0] == "--cartridge-json" && w[1] == bundle_compiled_manifest_path.display().to_string()
    }));

    // 8. `portia-cli inkling patch-alcoves --bundle-dir --l23-geodesic-antitilt --patch-exo-tokenizer` (`tensor_byte_delta == 0`!):
    let bundle_alcove_out = tmp.path().join("bundle_patched_alcoves_ckpt");
    let cli_bundle_alcoves = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "patch-alcoves",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--bundle-dir",
        cap_bundle_dir.to_str().expect("utf8"),
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--l23-geodesic-antitilt",
        "--copy-unmodified-shards",
        "--patch-exo-tokenizer",
        "--out-dir",
        bundle_alcove_out.to_str().expect("utf8"),
    ])
    .expect("parse patch-alcoves --bundle-dir");
    match cli_bundle_alcoves.command {
        Commands::Inkling { action } => {
            inkling_subcommand(action).expect("patch-alcoves --bundle-dir ok")
        }
        other => panic!("expected Inkling, got {other:?}"),
    }
    assert!(bundle_alcove_out.join("model.safetensors").is_file());
    let orig_st_len = std::fs::metadata(ckpt_dir.join("model.safetensors"))
        .expect("orig st")
        .len();
    let patched_st_len = std::fs::metadata(bundle_alcove_out.join("model.safetensors"))
        .expect("patched st")
        .len();
    assert_eq!(orig_st_len, patched_st_len, "in-place alcove + L23 geodesic patch must keep exact shard size");

    // 9. Unified `portia-cli export-safetensors` on 3D `Inkling2Loop` checkpoint + `--include-bank ExoPayload:edit --patch-exo-tokenizer`:
    let exported_3d_dir = tmp.path().join("exported_3d_inkling_ckpt");
    let cli_export_3d = Cli::try_parse_from([
        "portia-cli",
        "export-safetensors",
        "--checkpoint-dir",
        ckpt_dir.to_str().expect("utf8"),
        "--cartridge-json",
        bundle_compiled_manifest_path.to_str().expect("utf8"),
        "--out-dir",
        exported_3d_dir.to_str().expect("utf8"),
        "--include-bank",
        "ExoPayload:edit",
        "--copy-unmodified-shards",
        "--patch-exo-tokenizer",
        "--skeleton-safetensors",
        skel_out.to_str().expect("utf8"),
        "--pad-experts-to-multiple",
        "4",
    ])
    .expect("parse unified 3D export-safetensors");
    match cli_export_3d.command {
        Commands::ExportSafetensors {
            checkpoint_dir,
            cartridge_json,
            out_dir,
            include_banks,
            copy_unmodified_shards,
            static_only,
            patch_exo_tokenizer,
            skeleton_safetensors,
            pad_experts_to_multiple,
            zero_widen_slots,
            native_slot_replace,
            model_family,
            allow_cartridge_model_mismatch,
            placement_diagnostic,
            placement_evidence,
            placement_evidence_sha256,
        } => {
            let bank_selection =
                crate::cli_commands::ExportBankSelection::try_from_cli(static_only, &include_banks)
                    .expect("valid ExportBankSelection");
            crate::cli_commands::export_safetensors_subcommand(
                &checkpoint_dir,
                cartridge_json.as_deref(),
                &out_dir,
                bank_selection,
                copy_unmodified_shards,
                placement_diagnostic,
                placement_evidence,
                placement_evidence_sha256,
                patch_exo_tokenizer,
                skeleton_safetensors,
                pad_experts_to_multiple,
                zero_widen_slots,
                native_slot_replace,
                model_family,
                allow_cartridge_model_mismatch,
            )
            .expect("unified 3D export-safetensors ok")
        }
        other => panic!("expected ExportSafetensors, got {other:?}"),
    }
    let exported_cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(exported_3d_dir.join("config.json")).expect("read exported config.json"),
    )
    .expect("parse exported config.json");
    assert_eq!(exported_cfg["n_routed_experts"], 12); // 8 base + 4 padded
    let exported_tok =
        std::fs::read_to_string(exported_3d_dir.join("tokenizer.json")).expect("read exported tokenizer.json");
    assert!(exported_tok.contains(ExoChannel::Edit.token_str()));
}

#[test]
fn inkling_cli_remote_worker_url_uploads_blobs_and_downloads_bundles_without_checkpoint_dir() {
    use crate::cli_commands::inkling_cmd::verify_bundle_files_exist;
    use crate::cli_commands::{Cli, Commands};
    use portia_core::exo::{
        CaptureSpecItem, CaptureSpecManifest, ExoAnchorKind, HabitatKlResult,
        HippocraticPreflightReport, ParquetSafetensorsBundlePaths, PatchEvalArmSpec,
        PatchEvalArmWeights, PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec,
    };
    use sha2::{Digest, Sha256};
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader as TokioBufReader};
    use tokio::net::TcpListener as TokioTcpListener;

    let tmp = tempfile::tempdir().expect("tempdir");

    // Verify omitting BOTH `--checkpoint-dir` and `--worker-url` fails closed with clear guidance:
    let dummy_spec = tmp.path().join("dummy_spec.json");
    std::fs::write(&dummy_spec, "{}").expect("write dummy");
    for args in [
        vec!["portia-cli", "inkling", "hippocratic-preflight"],
        vec![
            "portia-cli",
            "inkling",
            "lab-capture",
            "--spec-json",
            dummy_spec.to_str().unwrap(),
        ],
        vec![
            "portia-cli",
            "inkling",
            "lab-eval-patch",
            "--spec-json",
            dummy_spec.to_str().unwrap(),
        ],
    ] {
        assert!(
            Cli::try_parse_from(args).is_err(),
            "clap must require --checkpoint-dir unless --worker-url is present"
        );
    }
    // Verify typed Inkling CLI door guards (`NonBaseCartridgeBank`, `VisitStepIndex < 48`,
    // `D1ExperimentArm`, and mutually-exclusive `--checkpoint-dir` vs `--worker-url`):
    for bad_args in [
        vec![
            "portia-cli",
            "inkling",
            "compile-manifest",
            "--bundle-dir",
            tmp.path().to_str().unwrap(),
            "--target-bank",
            "Base",
            "--out-json",
            dummy_spec.to_str().unwrap(),
        ],
        vec![
            "portia-cli",
            "inkling",
            "compile-manifest",
            "--bundle-dir",
            tmp.path().to_str().unwrap(),
            "--target-visit-step",
            "48",
            "--out-json",
            dummy_spec.to_str().unwrap(),
        ],
        vec![
            "portia-cli",
            "inkling",
            "lab-capture",
            "--checkpoint-dir",
            tmp.path().to_str().unwrap(),
            "--spec-json",
            dummy_spec.to_str().unwrap(),
            "--arm",
            "not_an_arm",
        ],
        vec![
            "portia-cli",
            "inkling",
            "lab-capture",
            "--checkpoint-dir",
            tmp.path().to_str().unwrap(),
            "--worker-url",
            "http://127.0.0.1:18880",
            "--spec-json",
            dummy_spec.to_str().unwrap(),
        ],
    ] {
        assert!(
            Cli::try_parse_from(&bad_args).is_err(),
            "expected invalid Inkling CLI args {:?} to be rejected at clap door",
            bad_args
        );
    }
    assert!(crate::cli_commands::InklingLabBackend::try_from_cli(
        Some(tmp.path().to_path_buf()),
        Some("http://127.0.0.1:18880".to_string()),
    )
    .is_err());
    assert!(crate::cli_commands::InklingLabBackend::try_from_cli(None, None).is_err());
    let blank_url_parsed = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "hippocratic-preflight",
        "--worker-url",
        "   ",
    ])
    .expect("clap accepts whitespace --worker-url");
    if let Commands::Inkling { action } = blank_url_parsed.command {
        let err = inkling_subcommand(action)
            .expect_err("blank --worker-url without --checkpoint-dir must fail closed");
        assert!(err.to_string().contains("--worker-url"));
    }

    let patch_st_path = tmp.path().join("delta_patch.safetensors");
    let patch_st_bytes = b"remote-delta-patch-safetensors";
    std::fs::write(&patch_st_path, patch_st_bytes).expect("write patch");
    let expected_patch_sha = hex::encode(Sha256::digest(patch_st_bytes));

    let cart_path = tmp.path().join("remote_cartridge.json");
    let cart_bytes = br#"{"model_id":"thinkingmachines/Inkling-2-Mini","widened_slots":0,"banks":{}}"#;
    std::fs::write(&cart_path, cart_bytes).expect("write cart");
    let expected_cart_sha = hex::encode(Sha256::digest(cart_bytes));

    let mk_bundle_shas = |n_rows: usize, run_tag: &str| -> (BTreeMap<String, Vec<u8>>, serde_json::Value) {
        let seed_dir = tmp.path().join(format!("seed_remote_bundle_{run_tag}"));
        let anchors: Vec<portia_compiler::inkling::D1AnchorRecord> = (0..n_rows)
            .map(|idx| portia_compiler::inkling::D1AnchorRecord {
                anchor_id: portia_core::AnchorId::new(idx as u64),
                parent_anchor_id: if idx == 0 {
                    portia_core::AnchorParent::Root
                } else {
                    portia_core::AnchorParent::ChildOf(portia_core::AnchorId::new(0))
                },
                run_id: run_tag.to_string(),
                task_id: format!("remote-task-{idx}"),
                arm: portia_core::exo::D1ExperimentArm::Patch,
                habitat: "Rust".to_string(),
                actor_id: "root".to_string(),
                role_stance: portia_core::ExoRoleStance::Implementer,
                turn_seq: idx as u32,
                anchor_kind: portia_core::exo::D1AnchorKind::Hinge(ExoAnchorKind::CotEndHandoff),
                episode_verdict: portia_core::exo::EpisodeH0Verdict::Passed,
                ..portia_compiler::inkling::D1AnchorRecord::default()
            })
            .collect();
        let vals = vec![1.5_f32; n_rows * 16];
        let st = portia_compiler::inkling::D1StatesTensors::from_f32_slices(
            vec![41_i16],
            n_rows,
            16,
            &vals,
            &vals,
            None,
        )
        .expect("seed states");
        portia_compiler::inkling::write_d1_bundle(&seed_dir, &anchors, &st, &[], &[])
            .expect("seed bundle");
        let pinned = portia_compiler::inkling::resolve_d1_bundle_read_paths(&seed_dir);
        let mut map = BTreeMap::new();
        let mut shas = serde_json::Map::new();
        for (fname, fpath) in [
            (ParquetSafetensorsBundlePaths::ANCHORS_FILENAME, &pinned.anchors_parquet),
            (
                ParquetSafetensorsBundlePaths::EXPERT_FIRES_FILENAME,
                &pinned.expert_fires_parquet,
            ),
            (ParquetSafetensorsBundlePaths::ATTN_SPANS_FILENAME, &pinned.attn_spans_parquet),
            (ParquetSafetensorsBundlePaths::STATES_FILENAME, &pinned.states_safetensors),
        ] {
            let bytes = std::fs::read(fpath).expect("read seed member");
            let sha = hex::encode(Sha256::digest(&bytes));
            map.insert(sha.clone(), bytes);
            shas.insert(fname.to_string(), serde_json::Value::String(sha));
        }
        (map, serde_json::Value::Object(shas))
    };

    let (cap_blobs, cap_bundle_json) = mk_bundle_shas(2, "cap");
    let (eval_blobs, eval_bundle_json) = mk_bundle_shas(3, "eval");
    let mut initial_blobs = BTreeMap::new();
    initial_blobs.extend(cap_blobs);
    initial_blobs.extend(eval_blobs);

    let blobs_store: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(initial_blobs));
    let lab_requests: Arc<Mutex<Vec<(String, serde_json::Value)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let deleted_blobs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio rt");
    let listener = rt
        .block_on(TokioTcpListener::bind("127.0.0.1:0"))
        .expect("bind");
    let addr = listener.local_addr().expect("addr");

    let blobs_srv = Arc::clone(&blobs_store);
    let reqs_srv = Arc::clone(&lab_requests);
    let dels_srv = Arc::clone(&deleted_blobs);

    rt.spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let blobs = Arc::clone(&blobs_srv);
            let reqs = Arc::clone(&reqs_srv);
            let dels = Arc::clone(&dels_srv);
            let cap_bj = cap_bundle_json.clone();
            let eval_bj = eval_bundle_json.clone();

            tokio::spawn(async move {
                let mut reader = TokioBufReader::new(&mut stream);
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).await.unwrap_or(0) == 0 {
                    return;
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_uppercase();
                let path = parts.next().unwrap_or("").to_string();
                let mut headers = BTreeMap::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                    }
                }
                let is_chunked = headers
                    .get("transfer-encoding")
                    .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
                let mut body = Vec::new();
                if is_chunked {
                    loop {
                        let mut sl = String::new();
                        let _ = reader.read_line(&mut sl).await;
                        let n = usize::from_str_radix(sl.trim(), 16).unwrap_or(0);
                        if n == 0 {
                            let mut tr = String::new();
                            let _ = reader.read_line(&mut tr).await;
                            break;
                        }
                        let mut ch = vec![0u8; n];
                        let _ = reader.read_exact(&mut ch).await;
                        body.extend_from_slice(&ch);
                        let mut crlf = [0u8; 2];
                        let _ = reader.read_exact(&mut crlf).await;
                    }
                } else if let Some(cl) = headers
                    .get("content-length")
                    .and_then(|v| v.parse::<usize>().ok())
                {
                    body.resize(cl, 0);
                    let _ = reader.read_exact(&mut body).await;
                }

                let send = |code: u16, reason: &str, ct: &str, b: &[u8]| {
                    let hdr = format!(
                        "HTTP/1.1 {code} {reason}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        b.len()
                    );
                    [hdr.as_bytes(), b].concat()
                };

                let resp_bytes = if let Some(sha) = path.strip_prefix("/blobs/") {
                    match method.as_str() {
                        "HEAD" => {
                            let ok = blobs.lock().unwrap().contains_key(sha);
                            send(if ok { 200 } else { 404 }, "OK", "application/octet-stream", b"")
                        }
                        "PUT" => {
                            let actual = hex::encode(Sha256::digest(&body));
                            assert_eq!(actual, sha);
                            blobs.lock().unwrap().insert(sha.to_string(), body);
                            send(201, "Created", "application/json", br#"{"stored":true}"#)
                        }
                        "GET" => {
                            let found = blobs.lock().unwrap().get(sha).cloned().expect("blob exists");
                            send(200, "OK", "application/octet-stream", &found)
                        }
                        "DELETE" => {
                            dels.lock().unwrap().push(sha.to_string());
                            blobs.lock().unwrap().remove(sha);
                            send(200, "OK", "application/json", br#"{"deleted":true}"#)
                        }
                        other => panic!("unexpected method {other}"),
                    }
                } else {
                    let payload: serde_json::Value = serde_json::from_slice(&body).expect("lab json");
                    reqs.lock().unwrap().push((path.clone(), payload));
                    let out_json = match path.as_str() {
                        "/lab/hippocratic" => serde_json::to_value(HippocraticPreflightReport {
                            habitats: vec![HabitatKlResult {
                                habitat: "Rust".to_string(),
                                num_prompts: 1,
                                num_tokens: 4,
                                mean_weighted_kl_nats: 1.1e-4,
                                max_weighted_kl_nats: 2.5e-4,
                                cot_truncated_pct: 0.0,
                                passed: true,
                            }],
                            max_weighted_kl_nats: 2.5e-4,
                            cot_truncated_pct: 0.0,
                            deepswe_firewall_clean: true,
                            passed: true,
                        })
                        .expect("hip json"),
                        "/lab/capture" => serde_json::json!({
                            "ok": true,
                            "num_anchors": 2,
                            "bundle_blobs": cap_bj,
                        }),
                        "/lab/eval_patch" => serde_json::json!({
                            "ok": true,
                            "arms_evaluated": ["stock", "overlay", "manifest"],
                            "bundle_blobs": eval_bj,
                        }),
                        other => panic!("unexpected path {other}"),
                    };
                    let b = serde_json::to_vec(&out_json).expect("vec");
                    send(200, "OK", "application/json", &b)
                };
                let _ = stream.write_all(&resp_bytes).await;
                let _ = stream.flush().await;
            });
        }
    });

    let worker_url = format!("http://{addr}/rpc");

    // 1. `hippocratic-preflight --worker-url` (no `--checkpoint-dir`):
    let hip_out = tmp.path().join("remote_hip.json");
    let cli_hip = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "hippocratic-preflight",
        "--worker-url",
        &worker_url,
        "--patch-safetensors",
        patch_st_path.to_str().unwrap(),
        "--is-delta",
        "--cartridge-json",
        cart_path.to_str().unwrap(),
        "--out-json",
        hip_out.to_str().unwrap(),
    ])
    .expect("parse remote hippocratic-preflight");
    match cli_hip.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("remote hippocratic ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    let hip_rep: HippocraticPreflightReport =
        serde_json::from_str(&std::fs::read_to_string(&hip_out).expect("read hip_out"))
            .expect("parse hip_out");
    assert!(hip_rep.passed);

    // 2. `lab-capture --worker-url` (no `--checkpoint-dir`), pre-seeded with a 1-row `current`
    //    generation to verify B11 atomic generation installation updates `current` -> 2-row generation!
    let cap_out_dir = tmp.path().join("remote_cap_bundle");
    {
        let old_a = vec![portia_compiler::inkling::D1AnchorRecord {
            anchor_id: portia_core::AnchorId::new(0),
            run_id: "stale-gen".into(),
            task_id: "stale-task".into(),
            ..portia_compiler::inkling::D1AnchorRecord::default()
        }];
        let old_st = portia_compiler::inkling::D1StatesTensors::from_f32_slices(
            vec![41_i16],
            1,
            16,
            &[0.25_f32; 16],
            &[0.25_f32; 16],
            None,
        )
        .unwrap();
        portia_compiler::inkling::write_d1_bundle(&cap_out_dir, &old_a, &old_st, &[], &[]).unwrap();
        assert_eq!(
            portia_compiler::inkling::validate_d1_bundle_dir(&cap_out_dir)
                .unwrap()
                .n_anchors,
            1
        );
    }
    let cap_spec = CaptureSpecManifest {
        items: vec![CaptureSpecItem {
            item_id: "c0".to_string(),
            habitat: "Rust".to_string(),
            prompt_wire: Some("Inspect".to_string()),
            ..CaptureSpecItem::default()
        }],
        anchor_kinds: vec![ExoAnchorKind::CotEndHandoff],
        out_dir: cap_out_dir.clone(),
        site_steps: Vec::new(),
        seed: Some(7),
    };
    let cap_spec_path = tmp.path().join("remote_cap_spec.json");
    std::fs::write(&cap_spec_path, serde_json::to_vec_pretty(&cap_spec).unwrap()).unwrap();
    let cli_cap = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-capture",
        "--worker-url",
        &worker_url,
        "--spec-json",
        cap_spec_path.to_str().unwrap(),
        "--cartridge-json",
        cart_path.to_str().unwrap(),
    ])
    .expect("parse remote lab-capture");
    match cli_cap.command {
        Commands::Inkling { action } => inkling_subcommand(action).expect("remote lab-capture ok"),
        other => panic!("expected Inkling, got {other:?}"),
    }
    let cap_paths = verify_bundle_files_exist(&cap_out_dir).expect("all 4 cap bundle files exist");
    assert!(cap_paths.states_safetensors.is_file());
    let cap_validated = portia_compiler::inkling::validate_d1_bundle_dir(&cap_out_dir)
        .expect("remote lab-capture must install verified generation updating current");
    assert_eq!(
        cap_validated.n_anchors, 2,
        "pre-existing 1-row current symlink must advance atomically to downloaded 2-row generation"
    );

    // 3. `lab-eval-patch --worker-url` (no `--checkpoint-dir`, uploads both SafetensorsOverlay & CartridgeManifest arms):
    let eval_out_dir = tmp.path().join("remote_eval_bundle");
    let eval_spec = PatchEvalSpecManifest {
        arms: BTreeMap::from([
            (
                "stock".to_string(),
                PatchEvalArmSpec {
                    wire_profile: None,
                    weights: PatchEvalArmWeights::UnpatchedStock,
                    description: None,
                },
            ),
            (
                "overlay".to_string(),
                PatchEvalArmSpec {
                    wire_profile: None,
                    weights: PatchEvalArmWeights::SafetensorsOverlay {
                        safetensors_path: patch_st_path.clone(),
                        is_delta: true,
                    },
                    description: None,
                },
            ),
            (
                "manifest".to_string(),
                PatchEvalArmSpec {
                    wire_profile: None,
                    weights: PatchEvalArmWeights::CartridgeManifest {
                        manifest_path: cart_path.clone(),
                    },
                    description: None,
                },
            ),
        ]),
        tasks_or_prompts: PatchEvalTargetSpec::Prompts {
            prompts: vec![PatchEvalPromptItem {
                item_id: "p0".to_string(),
                habitat: "Rust".to_string(),
                prompt_wire: "Solve".to_string(),
                max_new_tokens: Some(4),
                ..PatchEvalPromptItem::default()
            }],
        },
        seed: 11,
        out_dir: Some(eval_out_dir.clone()),
        anchor_kinds: vec![ExoAnchorKind::TurnOpenThink],
        site_steps: Vec::new(),
    };
    let eval_spec_path = tmp.path().join("remote_eval_spec.json");
    std::fs::write(&eval_spec_path, serde_json::to_vec_pretty(&eval_spec).unwrap()).unwrap();
    let cli_eval = Cli::try_parse_from([
        "portia-cli",
        "inkling",
        "lab-eval-patch",
        "--worker-url",
        &worker_url,
        "--spec-json",
        eval_spec_path.to_str().unwrap(),
    ])
    .expect("parse remote lab-eval-patch");
    match cli_eval.command {
        Commands::Inkling { action } => {
            inkling_subcommand(action).expect("remote lab-eval-patch ok")
        }
        other => panic!("expected Inkling, got {other:?}"),
    }
    let eval_paths =
        verify_bundle_files_exist(&eval_out_dir).expect("all 4 eval bundle files exist");
    assert!(eval_paths.anchors_parquet.is_file());

    // Verify wire payloads sent to `/lab/{hippocratic,capture,eval_patch}` carried exact blob SHAs and zero host paths:
    let seen = lab_requests.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].0, "/lab/hippocratic");
    assert_eq!(seen[0].1["patch_blob_sha256"], expected_patch_sha);
    assert_eq!(seen[0].1["cartridge_blob_sha256"], expected_cart_sha);
    assert_eq!(seen[1].0, "/lab/capture");
    assert_eq!(seen[1].1["cartridge_blob_sha256"], expected_cart_sha);
    assert_eq!(seen[2].0, "/lab/eval_patch");
    assert_eq!(seen[2].1["arm_blobs"]["overlay"], expected_patch_sha);
    assert_eq!(seen[2].1["arm_blobs"]["manifest"], expected_cart_sha);
    assert!(
        seen[2].1["spec"]["arms"]["overlay"]["weights"]
            .get("safetensors_path")
            .is_none(),
        "remote eval_patch spec must strip local safetensors_path"
    );
    assert!(
        deleted_blobs.lock().unwrap().is_empty(),
        "immutable CAS client (`S2-2C`) must never DELETE /blobs/{{sha}}"
    );

    rt.shutdown_background();
}
