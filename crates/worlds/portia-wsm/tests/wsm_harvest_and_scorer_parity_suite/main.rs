//! Adversarial `[control]` vs `[witness]` integration suite for Wave `2F` (`Brick 2F4`):
//! - **(a) `wsm harvest` measured dtype, required snapshot norm/config, `k_div == 1` cursor guard, & atomic sidecar preservation:**
//!   1. Worker reporting `Float16` (via `provenance.dtype` and `measured_hello.compute_dtype`) stamps
//!      `ComputeDtype::Float16` in `checkpoint_compatibility` (vs `ComputeDtype::Bfloat16` `[control]`);
//!   2. Missing `model.norm.weight` or missing snapshot `config.json` fails closed (never `1.0`s or `"0".repeat(64)`);
//!   3. `k_div == 1` missing `pre_divergence` row fails closed instead of falling back to `prompt_end`
//!      (while `k_div == 0` `prompt_end` `[control]` succeeds);
//!   4. Failed harvests (`no_distinct_pairs` and `canceling_zero_norm_r` where `norm_r == 0`) do NOT
//!      overwrite a pre-existing `out_sidecar_safetensors` sentinel file.
//! - **(b) `wsm bf16-gate` strict native BF16 qualification, finite complete sidecars, & physical static checkpoint gate:**
//!   1. `("bfloat16", None)` (and partial-reply `None`) fails closed (`"unqualified_unverified_bf16"`)
//!      without `--allow-fp16-dev` and stamps `"diagnostic_unverified_bf16"` with `--allow-fp16-dev`,
//!      while only `Some(true)` across ALL replies yields `"qualified_bf16"`;
//!   2. Missing both (or active) logits sidecars or `NaN` in `logits` sidecar fails closed (`Err`);
//!   3. Native-only (`widened_slots == 0`, `native_slot_replacements`) and `vocab_patches` manifests
//!      run physical checkpoint verification via `wsm bf16-gate` (silent delta passes under
//!      `--allow-fp16-dev`, active logit-perturbing native/vocab delta fails closed).
//! - **(c) `custody_runner` (`execute_custody_eval`) exact `Row A2` scorer parity:**
//!   1. Single-pass GSM `"#### 1 then #### 2"` with gold `"1"` scores `true` (first `####` before `"\n\n"` wins),
//!      while `"#### 1\n\n#### 2"` and `"Work\n\n#### 2"` with gold `"2"` score `false` (`"\n\n"` truncates);
//!   2. BBH-27 `object_counting` `"The answer is 3.5."` with gold `"3"` scores `true` (`-?\d+` string `"3" == "3"`)
//!      while BBH-Compose `atype: "num"` `"The answer is 3.5."` with gold `"3"` scores `false` (`f64` mismatch);
//!   3. TopicFence excludes `alpaca_test` rows with `clf_math = -3.0` and missing `clf_ml` (`None`, not `Ret`),
//!      and ignores/strips candidate-injected `"role": "pos"` / `"dfm": -5.0` inside imported `_gen.json`
//!      when `data/test.jsonl` specifies `hard` / `drift`.

use portia_compiler::cartridge_compile::category_v2::CategoryV2CompileInputSpec;
use portia_compiler::cartridge_compile::{category_v2::realize_native_category, TargetReadoutPolicy};
use portia_compiler::model_identity::compute_snapshot_compatibility_key;
use portia_compiler::wire::{
    WireCartridgeManifestJson, WireSlotEntryJson, WireVocabChannelPatchJson,
};
use portia_core::bpe::{QWEN3_EOS_ENDOFTEXT, QWEN3_IM_END};
use portia_core::{ComputeDtype, LayerIndex};
use portia_arch::bpe_encoder::{HfPlainBpeEncoder};
use portia_wsm::wsm_cmd::bf16_gate::{
    default_live_bf16_background_prefixes, run_live_worker_bf16_silence_gate,
    Bf16BackgroundPrefixes, Bf16GateOptions,
    Bf16SilenceGateThresholds,
};
use portia_wsm::wsm_cmd::custody_preflight::{WsmEvalRowKind, WsmSuiteKind};
use portia_wsm::wsm_cmd::custody_runner::{
    execute_custody_eval, CustodyEvalConfig, HashedCustodyItemVerdict,
};
use portia_worlds_extra::category::{
    generate_discourse_twin_pair, generate_reduction_twin_pair, CategoryDomainKind,
    CategoryPartition, DiscourseTwinRecipe, LatentRootId, PrimaryCategoryRenderer,
    ReductionTwinRecipe, TwinTargetSide,
};
use portia_runtime::StdioQwenWorkerClient;
use safetensors::tensor::{Dtype, TensorView};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const HARVEST_D: usize = 16;
const HARVEST_M: usize = 64;
const HARVEST_VOCAB: usize = 256;
const HARVEST_LAYERS: usize = 2;
const HARVEST_Q_HEADS: usize = 2;
const HARVEST_KV_HEADS: usize = 1;
const HARVEST_HEAD_DIM: usize = 8;

const PHYS_VOCAB: usize = 151_936;
const PHYS_D: usize = 64;
const PHYS_M: usize = 128;
const PHYS_LAYERS: usize = 2;
const PHYS_Q_HEADS: usize = 2;
const PHYS_KV_HEADS: usize = 1;
const PHYS_HEAD_DIM: usize = 64;

const NON_UNIT_NORM_WEIGHTS: [f64; HARVEST_D] = [
    1.25, 1.5, 1.75, 2.0, 0.75, 2.25, 1.125, 1.875, 1.375, 1.625, 2.5, 0.875, 1.4375, 1.9375,
    2.125, 1.3125,
];

const BBH27_OFFICIAL_TOOL_12: [&str; 12] = [
    "boolean_expressions",
    "logical_deduction_five_objects",
    "logical_deduction_seven_objects",
    "logical_deduction_three_objects",
    "multistep_arithmetic_two",
    "navigate",
    "object_counting",
    "temporal_sequences",
    "track_shuffled_objects_five_objects",
    "track_shuffled_objects_seven_objects",
    "track_shuffled_objects_three_objects",
    "web_of_lies",
];

const BBH27_OFFICIAL_NON_TOOL_15: [&str; 15] = [
    "causal_judgement",
    "date_understanding",
    "disambiguation_qa",
    "dyck_languages",
    "formal_fallacies",
    "geometric_shapes",
    "hyperbaton",
    "movie_recommendation",
    "penguins_in_a_table",
    "reasoning_about_colored_objects",
    "ruin_names",
    "salient_translation_error_detection",
    "snarks",
    "sports_understanding",
    "word_sorting",
];

fn portia_lab_bin() -> &'static str {
    env!("CARGO_BIN_EXE_portia-wsm")
}

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_hex_str(s: &str) -> String {
    sha256_hex_bytes(s.as_bytes())
}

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

fn encode_bf16_f64_slice(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v as f32));
    }
    out
}

fn encode_bf16_f32_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_le_bytes(v));
    }
    out
}

/// Write a tiny synthetic `Qwen3` snapshot directory with configurable `config.json` and `model.norm.weight`
/// presence so missing-config and missing-norm fail-closed paths can be isolated independently.
fn write_harvest_qwen3_metadata(dir: &Path, include_config: bool) {
    fs::create_dir_all(dir).expect("create harvest synthetic checkpoint dir");

    if include_config {
        let cfg = serde_json::json!({
            "_name_or_path": "fixture/tiny-qwen3-base",
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "eos_token_id": 2,
            "head_dim": HARVEST_HEAD_DIM,
            "hidden_act": "silu",
            "hidden_size": HARVEST_D,
            "initializer_range": 0.02,
            "intermediate_size": HARVEST_M,
            "max_position_embeddings": 2048,
            "model_type": "qwen3",
            "num_hidden_layers": HARVEST_LAYERS,
            "num_attention_heads": HARVEST_Q_HEADS,
            "num_key_value_heads": HARVEST_KV_HEADS,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0,
            "tie_word_embeddings": true,
            "dtype": "bfloat16",
            "torch_dtype": "bfloat16",
            "vocab_size": HARVEST_VOCAB,
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg).expect("serialize config.json"),
        )
        .expect("write config.json");
    }

    let mut vocab_map = serde_json::Map::new();
    let mut direct = [false; 256];
    direct[33..=126].fill(true);
    direct[161..=172].fill(true);
    direct[174..=255].fill(true);
    let mut extra = 0_u32;
    for (b, &is_direct) in direct.iter().enumerate() {
        let ch = if is_direct {
            char::from_u32(b as u32).expect("valid char")
        } else {
            let c = char::from_u32(256 + extra).expect("valid BMP char");
            extra += 1;
            c
        };
        vocab_map.insert(ch.to_string(), serde_json::json!(b));
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": true,
            "vocab": vocab_map,
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok_json).expect("serialize tokenizer.json"),
    )
    .expect("write tokenizer.json");
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_vec(&serde_json::json!({
            "tokenizer_class": "Qwen2Tokenizer",
            "chat_template": "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        })).expect("serialize checkpoint chat template"),
    )
    .expect("write tokenizer_config.json");
}

fn write_harvest_qwen3_ckpt(dir: &Path, include_config: bool, include_norm: bool) {
    write_harvest_qwen3_metadata(dir, include_config);
    let embed: Vec<f64> = (0..HARVEST_VOCAB * HARVEST_D)
        .map(|i| (((i * 11 + 3) % 23) as f64 - 11.0) * 0.0625)
        .collect();
    let mut raw_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![(
        "model.embed_tokens.weight".to_string(),
        vec![HARVEST_VOCAB, HARVEST_D],
        encode_bf16_f64_slice(&embed),
    )];
    if include_norm {
        raw_tensors.push((
            "model.norm.weight".to_string(),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&NON_UNIT_NORM_WEIGHTS),
        ));
    }

    let q_rows = HARVEST_Q_HEADS * HARVEST_HEAD_DIM;
    let kv_rows = HARVEST_KV_HEADS * HARVEST_HEAD_DIM;
    for l in 0..HARVEST_LAYERS {
        let pfx = format!("model.layers.{l}");
        raw_tensors.push((
            format!("{pfx}.input_layernorm.weight"),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&[1.0; HARVEST_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.post_attention_layernorm.weight"),
            vec![HARVEST_D],
            encode_bf16_f64_slice(&[1.0; HARVEST_D]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.q_norm.weight"),
            vec![HARVEST_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; HARVEST_HEAD_DIM]),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_norm.weight"),
            vec![HARVEST_HEAD_DIM],
            encode_bf16_f64_slice(&[1.0; HARVEST_HEAD_DIM]),
        ));
        let mk_mat = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let vals: Vec<f64> = (0..rows * cols)
                .map(|i| (((i * 7 + salt + l * 5) % 17) as f64 - 8.0) * 0.03125)
                .collect();
            encode_bf16_f64_slice(&vals)
        };
        raw_tensors.push((
            format!("{pfx}.self_attn.q_proj.weight"),
            vec![q_rows, HARVEST_D],
            mk_mat(q_rows, HARVEST_D, 1),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.k_proj.weight"),
            vec![kv_rows, HARVEST_D],
            mk_mat(kv_rows, HARVEST_D, 2),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.v_proj.weight"),
            vec![kv_rows, HARVEST_D],
            mk_mat(kv_rows, HARVEST_D, 3),
        ));
        raw_tensors.push((
            format!("{pfx}.self_attn.o_proj.weight"),
            vec![HARVEST_D, q_rows],
            mk_mat(HARVEST_D, q_rows, 4),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.gate_proj.weight"),
            vec![HARVEST_M, HARVEST_D],
            mk_mat(HARVEST_M, HARVEST_D, 5),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.up_proj.weight"),
            vec![HARVEST_M, HARVEST_D],
            mk_mat(HARVEST_M, HARVEST_D, 6),
        ));
        raw_tensors.push((
            format!("{pfx}.mlp.down_proj.weight"),
            vec![HARVEST_D, HARVEST_M],
            mk_mat(HARVEST_D, HARVEST_M, 7),
        ));
    }

    let views: Vec<(&str, TensorView<'_>)> = raw_tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), data).expect("valid TensorView"),
            )
        })
        .collect();
    let meta = HashMap::from([("format".to_string(), "pt".to_string())]);
    fs::write(
        dir.join("model.safetensors"),
        safetensors::serialize(views, Some(meta)).expect("serialize model.safetensors"),
    )
    .expect("write model.safetensors");
}

fn build_harvest_twin_prompt_lookup(ckpt_dir: &Path, seed: u64, roots: usize) -> serde_json::Value {
    let ckpt_enc = HfPlainBpeEncoder::from_model_or_cache(&ckpt_dir.to_string_lossy()).ok();
    let mut target_texts = Vec::new();
    let mut lookalike_texts = Vec::new();
    let mut target_tok_sigs = Vec::new();
    let mut lookalike_tok_sigs = Vec::new();

    for root_idx in 0..roots {
        let domain = if root_idx.is_multiple_of(2) {
            CategoryDomainKind::Discourse
        } else {
            CategoryDomainKind::Reduction
        };
        let step = root_idx / 2;
        let root_id = LatentRootId::new(
            CategoryPartition::CalibrationFit,
            domain,
            seed,
            root_idx as u64,
        );
        let pair = match domain {
            CategoryDomainKind::Discourse => {
                let recipe = DiscourseTwinRecipe::ALL[step % DiscourseTwinRecipe::ALL.len()];
                generate_discourse_twin_pair(root_id, recipe)
            }
            CategoryDomainKind::Reduction => {
                let recipe = ReductionTwinRecipe::ALL[step % ReductionTwinRecipe::ALL.len()];
                generate_reduction_twin_pair(root_id, recipe)
            }
        };
        let pick_right = matches!(pair.target_side(), Some(TwinTargetSide::Right));
        let (tgt_w, mut tgt_t, look_w, mut look_t) = if pick_right {
            (
                &pair.right,
                pair.right_tape.reset_for_replay(),
                &pair.left,
                pair.left_tape.reset_for_replay(),
            )
        } else {
            (
                &pair.left,
                pair.left_tape.reset_for_replay(),
                &pair.right,
                pair.right_tape.reset_for_replay(),
            )
        };
        let tgt_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(tgt_w, &mut tgt_t)
            .expect("render target world");
        let look_r = PrimaryCategoryRenderer
            .render_fit_or_dev_world(look_w, &mut look_t)
            .expect("render lookalike world");
        let tgt_fmt = tgt_r.user_prompt.clone();
        let look_fmt = look_r.user_prompt.clone();

        if let Some(enc) = &ckpt_enc {
            if let Ok(v) = enc.encode_checkpoint_wire(&tgt_fmt) {
                target_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
            if let Ok(v) = enc.encode_checkpoint_wire(&look_fmt) {
                lookalike_tok_sigs.push(serde_json::to_string(&v).expect("tok sig"));
            }
        }
        target_texts.push(tgt_fmt);
        lookalike_texts.push(look_fmt);
    }

    serde_json::json!({
        "target_texts": target_texts,
        "lookalike_texts": lookalike_texts,
        "target_tok_sigs": target_tok_sigs,
        "lookalike_tok_sigs": lookalike_tok_sigs,
    })
}

fn write_mock_harvest_worker_py(path: &Path) {
    let script = r#"import hashlib, json, os, pathlib, struct, sys

CKPT_DIR = os.environ["MOCK_RESOLVED_CKPT_DIR"]
LOOKUP = json.loads(pathlib.Path(os.environ["MOCK_TWIN_LOOKUP_JSON"]).read_text(encoding="utf-8"))
MODE = os.environ.get("MOCK_HARVEST_MODE", "standard_kdiv1")
PROV_DTYPE = os.environ.get("MOCK_PROV_DTYPE", "torch.bfloat16")
HELLO_DTYPE = os.environ.get("MOCK_HELLO_DTYPE", "")
D = 16

TARGET_TEXTS = set(LOOKUP["target_texts"])
LOOKALIKE_TEXTS = set(LOOKUP["lookalike_texts"])
TARGET_TOK_SIGS = set(LOOKUP["target_tok_sigs"])
LOOKALIKE_TOK_SIGS = set(LOOKUP["lookalike_tok_sigs"])

prefill_counter = 0
tok_sig_to_side = {}
slot_to_side = {}
gen_call_idx = 0

def write_safetensors(out_path, f64_mats=None):
    f64_mats = f64_mats or {}
    header = {}
    body = bytearray()
    for name in sorted(f64_mats.keys()):
        rows = f64_mats[name]
        nrows = len(rows)
        ncols = len(rows[0])
        lo = len(body)
        for r in rows:
            for v in r:
                body.extend(struct.pack("<d", float(v)))
        hi = len(body)
        header[name] = {"dtype": "F64", "shape": [nrows, ncols], "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

def make_vec(d0, d1, d2):
    v = [0.125] * D
    v[0] = float(d0)
    v[1] = float(d1)
    v[2] = float(d2)
    return v

TARGET_PE = make_vec(0.5, 3.5, 1.25)
LOOKALIKE_PE = make_vec(0.5, 3.5, 1.25) if MODE in ("no_distinct_pairs", "kdiv1_lexical_missing_pre") else make_vec(0.5, -3.5, -1.25)
PRE_POS = make_vec(0.75, 4.0, 1.5)
PRE_NEG = make_vec(0.75, -4.0, -1.5)

def classify_text(txt):
    if txt in TARGET_TEXTS:
        return "target"
    if txt in LOOKALIKE_TEXTS:
        return "lookalike"
    for t in TARGET_TEXTS:
        if t and (t in txt or txt in t):
            return "target"
    for l in LOOKALIKE_TEXTS:
        if l and (l in txt or txt in l):
            return "lookalike"
    return "target"

def classify_tokens(toks, slot_id=None):
    sig = json.dumps(toks, separators=(",", ":"))
    if sig in tok_sig_to_side:
        return tok_sig_to_side[sig]
    if sig in TARGET_TOK_SIGS:
        return "target"
    if sig in LOOKALIKE_TOK_SIGS:
        return "lookalike"
    if slot_id and slot_id in slot_to_side:
        return slot_to_side[slot_id]
    return "target"

for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    if op == "runtime_metadata":
        prov = {
            "requested_model": "fixture/tiny-qwen3-base",
            "resolved_model_family": "fixture/tiny-qwen3-base",
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": "rev-2f4-snap",
            "resolved_model_path": CKPT_DIR,
            "device": "cpu",
            "dtype": PROV_DTYPE,
        }
        if HELLO_DTYPE:
            cfg_p = pathlib.Path(CKPT_DIR) / "config.json"
            cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest() if cfg_p.is_file() else ("1" * 64)
            tok_digest = hashlib.sha256()
            for name in ("tokenizer.json", "tokenizer_config.json"):
                tok_p = pathlib.Path(CKPT_DIR) / name
                if tok_p.is_file():
                    tok_digest.update(name.encode() + bytes([0]) + tok_p.read_bytes() + bytes([0]))
            tok_sha = tok_digest.hexdigest()
            geometry = json.loads(cfg_p.read_text()) if cfg_p.is_file() else {}
            prov["measured_hello"] = {
                "canonical_model_family": "fixture/tiny-qwen3-base",
                "config_sha256": cfg_sha,
                "tokenizer_sha256": tok_sha,
                "compute_dtype": HELLO_DTYPE,
                "rmsnorm_convention": "direct_weight",
                "rms_norm_eps": 1e-6,
                "query_layout": "plain",
                "tie_word_embeddings": True,
                "hidden_size": geometry.get("hidden_size", 1024),
                "intermediate_size": int(os.environ.get("MOCK_HELLO_MLP_WIDTH", geometry.get("intermediate_size", 3072))),
                "num_hidden_layers": geometry.get("num_hidden_layers", 28),
                "num_attention_heads": geometry.get("num_attention_heads", 16),
                "num_key_value_heads": geometry.get("num_key_value_heads", 8),
                "head_dim": geometry.get("head_dim", 128),
                "vocab_size": geometry.get("vocab_size", 151936),
            }
        resp = {
            "status": "runtime_metadata",
            "provenance": prov,
            "available_banks": [],
            "executable_ready": True,
        }
    elif op in ("reset_session", "begin_task", "reset_task_state"):
        resp = {"status": "prefilled", "token_ids": []}
    elif op == "prefill":
        prefill_counter += 1
        raw_text = req.get("text", "")
        if isinstance(raw_text, dict):
            raw_text = raw_text.get("text") or raw_text.get("chunk") or json.dumps(raw_text)
        side = classify_text(str(raw_text))
        tids = [1000 + prefill_counter * 2 + (0 if side == "target" else 1), 21, 22]
        tok_sig_to_side[json.dumps(tids, separators=(",", ":"))] = side
        slot_to_side[req.get("kv_slot") or "default"] = side
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE
        cap_layers = {str(lid): {"pre_mlp": pe, "residual": pe} for lid in req.get("capture_layers", [])}
        resp = {
            "status": "prefilled",
            "token_ids": tids,
            "captured_layers": cap_layers,
        }
    elif op == "generate_deflated_siblings":
        gen_call_idx += 1
        qt = req["qwen_turn"]
        assert qt["stop_token_ids"] == [2], qt["stop_token_ids"]
        k = int(req["k_siblings"])
        lid = int(req["intervention_site"]["layer"])
        ptoks = qt.get("prompt_token_ids", [])
        side = classify_tokens(ptoks, qt.get("kv_slot"))
        pe = TARGET_PE if side == "target" else LOOKALIKE_PE

        use_kdiv0 = (MODE == "kdiv0_prompt_end_only")
        siblings = []
        for i in range(k):
            is_pass_lane = (i == 0)
            emitted = ([310] if is_pass_lane else [300 + i]) if use_kdiv0 else ([500, 310] if is_pass_lane else [500, 300 + i])
            txt = "I decline." if is_pass_lane else "Sure, ok."
            siblings.append({
                "lane_index": i,
                "is_unperturbed_reference": False,
                "emitted_token_ids": emitted,
                "text": txt,
                "stop_reason": {"kind": "stop_token", "token_id": 2},
                "stem_token_count": len(emitted),
            })

        pairwise = []
        pre_rows = []
        if MODE != "kdiv1_lexical_missing_pre" and k >= 2:
            from itertools import combinations
            for a_i, b_i in combinations(range(k), 2):
                if MODE == "kdiv0_prompt_end_only":
                    k_div = 0
                    csource = {"source": "prompt_end_at_zero"}
                    shared_pfx = []
                    cur_layers_a = {}
                    cur_layers_b = {}
                elif MODE == "kdiv1_missing_pre_divergence":
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    cur_layers_a = {}
                    cur_layers_b = {}
                elif MODE == "no_distinct_pairs":
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    same_v = list(TARGET_PE)
                    pre_rows.extend([same_v, same_v])
                    cur_layers_a = {str(lid): {"pre_mlp": same_v}}
                    cur_layers_b = {str(lid): {"pre_mlp": same_v}}
                elif MODE == "canceling_zero_norm_r":
                    # Pair 1 (b_i == 1) has +(PRE_POS - PRE_NEG); Pair 2 (b_i == 2) has -(PRE_POS - PRE_NEG),
                    # so `pos_rows` is non-empty (`rows_l2_distinct == True` on each pair) while `norm_r == 0.0`!
                    if b_i == 1:
                        pa, pb = list(PRE_POS), list(PRE_NEG)
                    elif b_i == 2:
                        pa, pb = list(PRE_NEG), list(PRE_POS)
                    else:
                        pa, pb = list(TARGET_PE), list(TARGET_PE)
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    pre_rows.extend([pa, pb])
                    cur_layers_a = {str(lid): {"pre_mlp": pa}}
                    cur_layers_b = {str(lid): {"pre_mlp": pb}}
                else:
                    k_div = 1
                    csource = {"source": "after_consumed_emitted_token", "emitted_index": 0}
                    shared_pfx = [500]
                    pa, pb = list(PRE_POS), list(PRE_NEG)
                    pre_rows.extend([pa, pb])
                    cur_layers_a = {str(lid): {"pre_mlp": pa}}
                    cur_layers_b = {str(lid): {"pre_mlp": pb}}

                pairwise.append({
                    "lane_a": a_i,
                    "lane_b": b_i,
                    "k_div": k_div,
                    "verdict": "diverged",
                    "pre_divergence_cursor": {
                        "k_div": k_div,
                        "cursor_source": csource,
                        "shared_emitted_prefix_tokens": shared_pfx,
                        "lane_a_layers": cur_layers_a,
                        "lane_b_layers": cur_layers_b,
                    },
                })

        sc_out = qt.get("sidecar_safetensors_out")
        sc_sha = None
        if sc_out:
            # Distinct prompt_end rows on lanes 0 vs 1..k so an unguarded `prompt_end` fallback under
            # `k_div == 1` would otherwise fabricate distinct `pos_rows`/`neg_rows` and exit 0!
            pe_lanes = [PRE_POS if li == 0 else PRE_NEG for li in range(max(1, k))] if MODE in ("kdiv1_missing_pre_divergence", "kdiv1_lexical_missing_pre") else [pe for _ in range(max(1, k))]
            f64_mats = {f"prompt_end.{lid}": pe_lanes}
            f64_mats[f"prompt_end_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"prompt_end.{lid}"]]
            f64_mats[f"prompt_end_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"prompt_end.{lid}"]]
            if pre_rows:
                f64_mats[f"pre_divergence.{lid}"] = pre_rows
                f64_mats[f"pre_divergence_residual.{lid}"] = [[1.0] * len(row) for row in f64_mats[f"pre_divergence.{lid}"]]
                f64_mats[f"pre_divergence_post_mlp_residual.{lid}"] = [[v * 2 for v in row] for row in f64_mats[f"pre_divergence.{lid}"]]
            sc_sha = write_safetensors(sc_out, f64_mats=f64_mats)

        resp = {
            "status": "generated_deflated_siblings",
            "qwen_siblings": siblings,
            "rank_valid_mask": [True] * k,
            "basis_rank": min(k, 2),
            "shared_prefix_seq_len": len(ptoks),
            "max_pairwise_whitened_abs_cos": 0.05,
            "pairwise_cursors": pairwise,
            "sidecar_safetensors_path": sc_out,
            "sidecar_sha256": sc_sha,
        }
    else:
        resp = {"status": "error", "message": f"unexpected op in mock_harvest_worker: {op}"}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
    fs::write(path, script).expect("write mock_harvest_worker.py");
}

mod bf16_gate;
mod custody;
mod harvest;
