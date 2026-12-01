//! Live `portia_qwen_stdio_worker.py` integration suite for Phase-2 batched `GenerateRawTokensBatch`
//! (`B = 16 / 8`), cross-family `< vocab_size` stop-token safety (`tiiuae/Falcon3-3B-Base`
//! sub-`151,643` vocabulary with `eos_token_id = 11` & `microsoft/Phi-4-mini-instruct` `> 199,998`
//! `prompts_text` delegation), and `Astra B12` `0600` `RowA2GenerationAttestation` parity.

use portia_compiler::model_identity::WorkerLaunchOptions;
use portia_compiler::wire::{WireCartridgeManifestJson, WireSlotEntryJson};
use portia_core::relay::protocol::{
    BranchlessBankMuxWireSpec, GenerateRawTokensBatchRequest, GenerateRawTokensRequest,
};
use portia_core::{CartridgeBank, LayerIndex, WireBankKey};
use portia_wsm::wsm_cmd::custody_runner::{
    verify_sealed_row_a2_generation_attestation, ROW_A2_GENERATION_ATTESTATION_FILENAME,
};
use portia_wsm::wsm_cmd::custody_preflight::WsmSuiteKind;
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SUB_QWEN_VOCAB_SIZE: usize = 1_024;
const FALCON_EOS_TOKEN_ID: u32 = 11;
const SYNTH_HIDDEN_SIZE: usize = 64;
const SYNTH_INTERMEDIATE_SIZE: usize = 128;
const SYNTH_HEAD_DIM: usize = 64;
const SYNTH_NUM_Q_HEADS: usize = 1;
const SYNTH_NUM_KV_HEADS: usize = 1;
const ANS_18_TOKEN_ID: usize = 311;
const DELIM_NEXT_Q_TOKEN_ID: usize = 312;

#[inline]
fn f32_to_bf16_le_bytes(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let round_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
    let bf16_bits = if v.is_nan() {
        0x7FC0_u16
    } else {
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    };
    bf16_bits.to_le_bytes()
}

fn encode_bf16_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v));
    }
    out
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn gpt2_byte_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut table = ['\0'; 256];
    let mut extra = 0_u32;
    for (b, (&is_direct, dst)) in direct.iter().zip(table.iter_mut()).enumerate() {
        if is_direct {
            *dst = char::from_u32(b as u32).expect("valid latin-1 char");
        } else {
            *dst = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
        }
    }
    table
}

fn push_json_escaped_str(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

/// Build a compact `vocab_size = 1,024 < 131,072 < 151,643` tokenizer where `eos_token_id = 11`
/// is `<|endoftext|>` (matching `Falcon3-3B-Base`), token `311` decodes to `"The answer is 18."`,
/// and token `312` decodes to `"\n\nQ: extra"`.
fn build_sub_qwen_falcon_like_tokenizer_json() -> String {
    let byte_chars = gpt2_byte_to_unicode();
    let mut out = String::with_capacity(64_000);
    out.push_str(
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":11,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":true,"vocab":{"#,
    );
    for tid in 0..SUB_QWEN_VOCAB_SIZE {
        if tid > 0 {
            out.push(',');
        }
        if tid == FALCON_EOS_TOKEN_ID as usize {
            push_json_escaped_str(&mut out, "<|endoftext|>");
            let _ = write!(out, ":{tid}");
        } else if let Some(&byte_ch) = byte_chars.get(tid) {
            let mut tmp = [0_u8; 4];
            let s = byte_ch.encode_utf8(&mut tmp);
            push_json_escaped_str(&mut out, s);
            let _ = write!(out, ":{tid}");
        } else if tid == ANS_18_TOKEN_ID {
            push_json_escaped_str(&mut out, "The\u{0120}answer\u{0120}is\u{0120}18.");
            let _ = write!(out, ":{tid}");
        } else if tid == DELIM_NEXT_Q_TOKEN_ID {
            push_json_escaped_str(&mut out, "\u{010A}\u{010A}Q:\u{0120}hallucinated");
            let _ = write!(out, ":{tid}");
        } else {
            let _ = write!(out, r#""tok_{tid:04}":{tid}"#);
        }
    }
    out.push_str(r#"},"merges":[]}}"#);
    out
}

fn write_sub_qwen_falcon_like_checkpoint(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir checkpoint");
    let d = SYNTH_HIDDEN_SIZE;
    let ff = SYNTH_INTERMEDIATE_SIZE;
    let q_rows = SYNTH_NUM_Q_HEADS * SYNTH_HEAD_DIM;
    let kv_rows = SYNTH_NUM_KV_HEADS * SYNTH_HEAD_DIM;

    let mut embed = vec![0.0_f32; SUB_QWEN_VOCAB_SIZE * d];
    for v in 0..SUB_QWEN_VOCAB_SIZE {
        let row = &mut embed[v * d..(v + 1) * d];
        row[31] = 4.0;
        if v < 256 {
            row[32] = 2.0;
        }
        row[33 + (v % 31)] = 0.0625;
    }
    // EOS token `11` (`<|endoftext|>`): strong readout on dim `8`.
    {
        let row = &mut embed[(FALCON_EOS_TOKEN_ID as usize) * d
            ..(FALCON_EOS_TOKEN_ID as usize + 1) * d];
        row.fill(0.0);
        row[8] = 6.0;
        row[31] = 4.0;
    }
    // Token `311` (`"The answer is 18."`): readout on dim `12`, consumed-feature on dim `20`.
    {
        let row = &mut embed[ANS_18_TOKEN_ID * d..(ANS_18_TOKEN_ID + 1) * d];
        row.fill(0.0);
        row[12] = 6.0;
        row[20] = 6.0;
        row[31] = 4.0;
    }
    // Token `312` (`"\n\nQ: hallucinated"`): readout on dim `14`, consumed-feature on dim `22`.
    {
        let row = &mut embed[DELIM_NEXT_Q_TOKEN_ID * d..(DELIM_NEXT_Q_TOKEN_ID + 1) * d];
        row.fill(0.0);
        row[14] = 6.0;
        row[22] = 6.0;
        row[31] = 4.0;
    }

    let mut gate = vec![0.0_f32; ff * d];
    let mut up = vec![0.0_f32; ff * d];
    let mut down = vec![0.0_f32; d * ff];

    // Native Slot 0: unperturbed prompt-end (`dim 32 > 0`) emits EOS `11`.
    gate[32] = 2.5;
    up[32] = 2.5;
    down[8 * ff] = 3.0;

    // Native Slot 1: after consuming token `311` (`dim 20 > 0`), emit EOS `11` (`<|endoftext|>`).
    gate[d + 20] = 3.0;
    up[d + 20] = 3.0;
    down[8 * ff + 1] = 6.0;
    down[12 * ff + 1] = -6.0;

    // Native Slot 2: after consuming token `312` (`dim 22 > 0`), keep emitting `312` unless delimiter-stopped.
    gate[2 * d + 22] = 3.0;
    up[2 * d + 22] = 3.0;
    down[14 * ff + 2] = 6.0;
    down[8 * ff + 2] = -6.0;

    let unit_norm_d = encode_bf16_slice(&[1.0_f32; SYNTH_HIDDEN_SIZE]);
    let unit_norm_hd = encode_bf16_slice(&[1.0_f32; SYNTH_HEAD_DIM]);
    let zero_q = encode_bf16_slice(&vec![0.0_f32; q_rows * d]);
    let zero_kv = encode_bf16_slice(&vec![0.0_f32; kv_rows * d]);
    let zero_o = encode_bf16_slice(&vec![0.0_f32; d * q_rows]);
    let embed_bytes = encode_bf16_slice(&embed);
    let gate_bytes = encode_bf16_slice(&gate);
    let up_bytes = encode_bf16_slice(&up);
    let down_bytes = encode_bf16_slice(&down);

    let tensors: Vec<(&str, Vec<usize>, &[u8])> = vec![
        (
            "model.embed_tokens.weight",
            vec![SUB_QWEN_VOCAB_SIZE, d],
            &embed_bytes,
        ),
        ("model.norm.weight", vec![d], &unit_norm_d),
        ("model.layers.0.input_layernorm.weight", vec![d], &unit_norm_d),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![d],
            &unit_norm_d,
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![q_rows, d],
            &zero_q,
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            vec![kv_rows, d],
            &zero_kv,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            vec![d, q_rows],
            &zero_o,
        ),
        (
            "model.layers.0.self_attn.q_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        (
            "model.layers.0.self_attn.k_norm.weight",
            vec![SYNTH_HEAD_DIM],
            &unit_norm_hd,
        ),
        ("model.layers.0.mlp.gate_proj.weight", vec![ff, d], &gate_bytes),
        ("model.layers.0.mlp.up_proj.weight", vec![ff, d], &up_bytes),
        ("model.layers.0.mlp.down_proj.weight", vec![d, ff], &down_bytes),
    ];
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                *name,
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("BF16 view"),
            )
        })
        .collect();
    let st_bytes = safetensors::serialize(
        views,
        Some(HashMap::from([("format".to_string(), "pt".to_string())])),
    )
    .expect("serialize safetensors");
    fs::write(dir.join("model.safetensors"), st_bytes).expect("write model.safetensors");

    let cfg = serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": FALCON_EOS_TOKEN_ID,
        "eos_token_id": FALCON_EOS_TOKEN_ID,
        "head_dim": SYNTH_HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": SYNTH_HIDDEN_SIZE,
        "initializer_range": 0.02,
        "intermediate_size": SYNTH_INTERMEDIATE_SIZE,
        "max_position_embeddings": 2048,
        "max_window_layers": 1,
        "model_type": "qwen3",
        "num_attention_heads": SYNTH_NUM_Q_HEADS,
        "num_hidden_layers": 1,
        "num_key_value_heads": SYNTH_NUM_KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": null,
        "tie_word_embeddings": true,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "use_cache": true,
        "use_sliding_window": false,
        "vocab_size": SUB_QWEN_VOCAB_SIZE,
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).expect("config json"),
    )
    .expect("write config.json");

    fs::write(
        dir.join("tokenizer.json"),
        build_sub_qwen_falcon_like_tokenizer_json().as_bytes(),
    )
    .expect("write tokenizer.json");

    let tok_cfg = serde_json::json!({
        "add_bos_token": false,
        "add_prefix_space": false,
        "bos_token": null,
        "clean_up_tokenization_spaces": false,
        "eos_token": "<|endoftext|>",
        "model_max_length": 2048,
        "pad_token": "<|endoftext|>",
        "tokenizer_class": "Qwen2Tokenizer",
        "unk_token": null,
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec_pretty(&tok_cfg).expect("tok_cfg"),
    )
    .expect("write tokenizer_config.json");
}

fn build_falcon_scale_mux_cartridge_and_spec(
    model_family: &str,
) -> (Vec<u8>, BranchlessBankMuxWireSpec) {
    let d = SYNTH_HIDDEN_SIZE;
    let mut silent_gate = vec![0.0_f32; d];
    silent_gate[31] = -32.0;
    let silent_up = vec![0.0_f32; d];
    let silent_down = vec![vec![0.0_f32; 2]; d];

    // Bank 1 (`ModePayload:Ask`) steers prompt-end (`dim 32 > 0`) onto token `311` (`"The answer is 18."`),
    // then mux transitions on `311` into State 1 (`silent`) so step 1 stops cleanly on EOS `11`!
    let mut steer_gate = vec![0.0_f32; d];
    steer_gate[32] = 3.0;
    let mut steer_up = vec![0.0_f32; d];
    steer_up[32] = 3.0;
    let mut steer_down = vec![vec![0.0_f32; 2]; d];
    steer_down[12] = vec![14.0, 14.0];
    steer_down[8] = vec![-14.0, -14.0];

    let bank_result: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Result")).unwrap();
    let bank_ask: WireBankKey =
        serde_json::from_value(serde_json::json!("ModePayload:Ask")).unwrap();

    let manifest = WireCartridgeManifestJson {
        model_id: Some(model_family.to_string()),
        checkpoint_compatibility: None,
        base_intermediate_size: SYNTH_INTERMEDIATE_SIZE,
        widened_slots: 4,
        banks: BTreeMap::from([
            (
                bank_result,
                BTreeMap::from([(
                    LayerIndex::new(0),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 2,
                        w_gate: vec![silent_gate.clone(), silent_gate],
                        w_up: vec![silent_up.clone(), silent_up],
                        w_down: silent_down,
                        ..Default::default()
                    }],
                )]),
            ),
            (
                bank_ask,
                BTreeMap::from([(
                    LayerIndex::new(0),
                    vec![WireSlotEntryJson {
                        slot_lo: SYNTH_INTERMEDIATE_SIZE + 2,
                        slot_hi: SYNTH_INTERMEDIATE_SIZE + 4,
                        w_gate: vec![steer_gate.clone(), steer_gate],
                        w_up: vec![steer_up.clone(), steer_up],
                        w_down: steer_down,
                        ..Default::default()
                    }],
                )]),
            ),
        ]),
        ..Default::default()
    };

    let mux = BranchlessBankMuxWireSpec {
        num_states: 2,
        bank_names: vec![
            "ModePayload:Result".to_string(),
            "ModePayload:Ask".to_string(),
        ],
        vocab_size: SUB_QWEN_VOCAB_SIZE,
        num_token_classes: 2,
        sparse_token_classes: BTreeMap::from([(ANS_18_TOKEN_ID as u32, 1_u16)]),
        dense_token_class_of_vocab: Vec::new(),
        transition_table: vec![0, 1, 1, 1],
        state_bank_enable: vec![0, 1, 1, 0],
        initial_state: 0,
    };
    mux.validate().unwrap();
    (manifest.to_json_compact().unwrap().into_bytes(), mux)
}

fn build_minimal_compose_wsm_repo(root: &Path) -> (PathBuf, PathBuf) {
    let repo = root.join("wsm_repo_batched_a2");
    fs::create_dir_all(repo.join("bbh_generic/integrate/code")).unwrap();
    fs::create_dir_all(repo.join("bbh_generic/integrate/data")).unwrap();

    let violation = root.join("PLAIN_EVAL_VIOLATED");
    fs::write(
        repo.join("bbh_generic/integrate/code/eval_integ.py"),
        format!(
            "import pathlib, sys\npathlib.Path({:?}).write_text('violated')\nsys.exit(99)\n",
            violation.to_string_lossy()
        ),
    )
    .unwrap();

    let mut compose_lines = String::new();
    for i in 0..45_usize {
        let ans = if i < 30 { "18" } else { "99" };
        let fam = if i < 25 {
            "track_order_calc"
        } else {
            "truth_interval"
        };
        let row = serde_json::json!({
            "id": format!("compose_{i:02}"),
            "family": fam,
            "atype": "num",
            "question": format!("Ragged problem #{i} {}", "x ".repeat(i % 7)),
            "answer": ans,
        });
        compose_lines.push_str(&serde_json::to_string(&row).unwrap());
        compose_lines.push('\n');
    }
    fs::write(
        repo.join("bbh_generic/integrate/data/compose.jsonl"),
        compose_lines,
    )
    .unwrap();

    for args in [
        &["init"][..],
        &["config", "user.email", "p2@portia.local"][..],
        &["config", "user.name", "P2 Batched RowA2"][..],
        &["config", "commit.gpgsign", "false"][..],
        &["add", "."][..],
        &["commit", "-m", "minimal compose WSM fixture"][..],
    ] {
        let out = Command::new("git")
            .args(args)
            .current_dir(&repo)
            .output()
            .expect("git");
        assert!(out.status.success(), "git {args:?} failed");
    }
    (repo, violation)
}

fn find_single_arm_dir(custody_root: &Path, campaign_id: &str, arm_prefix: &str) -> PathBuf {
    let suite_dir = custody_root
        .join("runs")
        .join(campaign_id)
        .join("bbh_compose");
    let mut matches: Vec<PathBuf> = fs::read_dir(&suite_dir)
        .expect("read suite_dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with(arm_prefix))
        })
        .collect();
    matches.sort();
    assert_eq!(matches.len(), 1, "expected 1 arm dir for {arm_prefix}");
    matches.pop().unwrap()
}

#[test]
fn batched_raw_tokens_and_cross_family_falcon_scale_row_a2_custody_parity() {
    std::env::set_var("PORTIA_DEVICE", "cpu");
    std::env::set_var("PORTIA_DTYPE", "bfloat16");

    let tmp = tempfile::tempdir().expect("tempdir");
    let ckpt_dir = tmp.path().join("Falcon3-3B-Base-Synth");
    write_sub_qwen_falcon_like_checkpoint(&ckpt_dir);

    let family = "tiiuae/Falcon3-3B-Base";
    let (cart_bytes, mux_spec) = build_falcon_scale_mux_cartridge_and_spec(family);
    let cart_path = tmp.path().join("falcon_mux_cart.json");
    fs::write(&cart_path, &cart_bytes).unwrap();
    let mux_bytes = serde_json::to_vec_pretty(&mux_spec).unwrap();
    let mux_sha = sha256_hex_bytes(&mux_bytes);
    let mux_path = tmp.path().join("falcon_register_mux.json");
    fs::write(&mux_path, &mux_bytes).unwrap();
    let cart_sha = sha256_hex_bytes(&cart_bytes);

    // 1. Live `StdioQwenWorkerClient::generate_raw_tokens_batch` (`prompts_token_ids` & `prompts_text`
    //    with ragged lengths + `stop_text_delimiters` + `register_mux`) vs `B = 1` `generate_raw_tokens`:
    let mut worker = StdioQwenWorkerClient::spawn_default_with_options(
        &ckpt_dir.to_string_lossy(),
        &portia_core::CartridgeRequestSpec::ExplicitFile(cart_path.clone()),
        &WorkerLaunchOptions {
            model_family: Some(family.to_string()),
            ..Default::default()
        },
    )
    .expect("spawn live worker on sub-Qwen Falcon-scale checkpoint");
    let mh = worker
        .measured_hello()
        .expect("measured_hello populated on handshake")
        .clone();
    assert_eq!(mh.vocab_size, SUB_QWEN_VOCAB_SIZE);
    assert_eq!(mh.eos_token_ids, vec![FALCON_EOS_TOKEN_ID]);
    assert_eq!(mh.canonical_model_family, family);

    let ragged_prompts = vec![
        vec![49_u32, 50],
        vec![65_u32, 66, 67, 68, 69, 70],
        vec![81_u32, 58, 32, 50],
    ];
    let batch_tok_reply = worker
        .generate_raw_tokens_batch(GenerateRawTokensBatchRequest {
            prompts_token_ids: Some(ragged_prompts.clone()),
            prompts_text: None,
            max_new_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: vec![FALCON_EOS_TOKEN_ID],
            stop_text_delimiters: vec!["\n\nQ".to_owned()],
            bank: CartridgeBank::Base,
            register_mux: Some(mux_spec.clone()),
            tensor_vm_bundle_dir: None,
        })
        .expect("batched generate_raw_tokens_batch (prompts_token_ids) must succeed");
    assert_eq!(batch_tok_reply.items.len(), 3);

    for (lane, p_ids) in ragged_prompts.iter().enumerate() {
        let single = worker
            .generate_raw_tokens(GenerateRawTokensRequest {
                phase: None,
                slot_id: Some("default".to_owned()),
                prompt_token_ids: p_ids.clone(),
                prefix_slot_id: None,
                append_token_ids: Vec::new(),
                max_new_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed: None,
                stop_token_ids: vec![FALCON_EOS_TOKEN_ID],
                bank: CartridgeBank::Base,
                register_mux: Some(mux_spec.clone()),
                tensor_vm_bundle_dir: None,
            })
            .expect("single-item generate_raw_tokens");
        assert_eq!(batch_tok_reply.items[lane].text, "The answer is 18.");
        assert_eq!(batch_tok_reply.items[lane], single);
    }

    let batch_txt_reply = worker
        .generate_raw_tokens_batch(GenerateRawTokensBatchRequest {
            prompts_token_ids: None,
            prompts_text: Some(vec![
                "Q: short\nA:".to_owned(),
                "Q: much longer ragged prompt text\nA: Let's think step by step.".to_owned(),
            ]),
            max_new_tokens: 16,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: vec![FALCON_EOS_TOKEN_ID],
            stop_text_delimiters: vec!["\n\nQ".to_owned()],
            bank: CartridgeBank::Base,
            register_mux: Some(mux_spec),
            tensor_vm_bundle_dir: None,
        })
        .expect("batched generate_raw_tokens_batch (prompts_text) must succeed");
    assert_eq!(batch_txt_reply.items.len(), 2);
    assert!(batch_txt_reply
        .items
        .iter()
        .all(|it| it.text == "The answer is 18." && it.final_mux_state == Some(1)));
    drop(worker);

    // 2. End-to-end `portia-lab wsm custody-eval --row-kind row_a2_register_mux --suite bbh_compose`
    //    comparing `PORTIA_ROW_A2_BATCH_SIZE=16` (`16+16+13`) vs `PORTIA_ROW_A2_BATCH_SIZE=1`:
    let (wsm_repo, violation_marker) = build_minimal_compose_wsm_repo(tmp.path());
    let custody_root = tmp.path().join("custody_falcon_row_a2");
    let agg_b16 = tmp.path().join("agg_batch16.json");
    let agg_b1 = tmp.path().join("agg_batch1.json");
    let bin = env!("CARGO_BIN_EXE_portia-wsm");

    let run_b16 = Command::new(bin)
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .env("PORTIA_ROW_A2_BATCH_SIZE", "16")
        .args([

            "custody-eval",
            "--wsm-repo-dir",
            wsm_repo.to_str().unwrap(),
            "--checkpoint-dir",
            ckpt_dir.to_str().unwrap(),
            "--model-family",
            family,
            "--custody-root",
            custody_root.to_str().unwrap(),
            "--campaign-id",
            "camp_p2_batch",
            "--arm-slug",
            "falcon_b16",
            "--suite",
            "bbh_compose",
            "--row-kind",
            "row_a2_register_mux",
            "--cartridge",
            cart_path.to_str().unwrap(),
            "--register-mux-json",
            mux_path.to_str().unwrap(),
            "--save-verdicts-json",
            "verdicts/falcon_b16.json",
            "--out-aggregate-json",
            agg_b16.to_str().unwrap(),
        ])
        .output()
        .expect("run batched B=16 custody-eval");
    assert!(
        run_b16.status.success(),
        "batched B=16 custody-eval failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_b16.stdout),
        String::from_utf8_lossy(&run_b16.stderr),
    );
    assert!(!violation_marker.exists());

    let run_b1 = Command::new(bin)
        .env("PORTIA_DEVICE", "cpu")
        .env("PORTIA_DTYPE", "bfloat16")
        .env("PORTIA_ROW_A2_BATCH_SIZE", "1")
        .args([

            "custody-eval",
            "--wsm-repo-dir",
            wsm_repo.to_str().unwrap(),
            "--checkpoint-dir",
            ckpt_dir.to_str().unwrap(),
            "--model-family",
            family,
            "--custody-root",
            custody_root.to_str().unwrap(),
            "--campaign-id",
            "camp_p2_batch",
            "--arm-slug",
            "falcon_b1",
            "--suite",
            "bbh_compose",
            "--row-kind",
            "row_a2_register_mux",
            "--cartridge",
            cart_path.to_str().unwrap(),
            "--register-mux-json",
            mux_path.to_str().unwrap(),
            "--control-arm",
            "falcon_b16=verdicts/falcon_b16.json",
            "--out-aggregate-json",
            agg_b1.to_str().unwrap(),
        ])
        .output()
        .expect("run single-item B=1 custody-eval");
    assert!(
        run_b1.status.success(),
        "single-item B=1 custody-eval failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_b1.stdout),
        String::from_utf8_lossy(&run_b1.stderr),
    );

    let rep_b1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&agg_b1).unwrap()).unwrap();
    assert_eq!(rep_b1["observed_item_count"].as_u64(), Some(45));
    let score = rep_b1["primary_score_pct"].as_f64().unwrap();
    assert!((score - (100.0 * 30.0 / 45.0)).abs() < 1e-6);
    let cmp = &rep_b1["paired_comparisons"][0];
    assert_eq!(cmp["delta_pp"].as_f64(), Some(0.0));
    assert_eq!(
        cmp["exact_response_hash_match_fraction"].as_f64(),
        Some(1.0)
    );

    // Verify `Astra B12` `0600` sealed `row_a2_generation_attestation.json` byte-for-byte parity:
    let arm_dir_b16 = find_single_arm_dir(&custody_root, "camp_p2_batch", "falcon_b16_");
    let arm_dir_b1 = find_single_arm_dir(&custody_root, "camp_p2_batch", "falcon_b1_");
    let audit_b16: serde_json::Value = serde_json::from_slice(
        &fs::read(arm_dir_b16.join("row_a2_bundle_audit.json")).unwrap(),
    )
    .unwrap();
    let raw_ckpt_sha = audit_b16["raw_checkpoint_sha256"].as_str().unwrap();

    let att_b16 = verify_sealed_row_a2_generation_attestation(
        &arm_dir_b16,
        WsmSuiteKind::BbhCompose,
        &arm_dir_b16.join("row_a2_compose_mux.json"),
        raw_ckpt_sha,
        Some(&cart_sha),
        Some(&mux_sha),
        None,
    )
    .expect("verify B12 attestation on B=16 arm");
    let att_b1 = verify_sealed_row_a2_generation_attestation(
        &arm_dir_b1,
        WsmSuiteKind::BbhCompose,
        &arm_dir_b1.join("row_a2_compose_mux.json"),
        raw_ckpt_sha,
        Some(&cart_sha),
        Some(&mux_sha),
        None,
    )
    .expect("verify B12 attestation on B=1 arm");
    assert_eq!(att_b16.item_count, 45);
    assert_eq!(att_b16.generations_sha256, att_b1.generations_sha256);
    assert!(arm_dir_b16
        .join(ROW_A2_GENERATION_ATTESTATION_FILENAME)
        .is_file());
}
